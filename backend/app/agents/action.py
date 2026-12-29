import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.status_transitions import transition_grievance
from app.db.models import (
    CaseAssignment,
    Category,
    Grievance,
    OutboxEvent,
)

_MAX_DELIVERY_ATTEMPTS = 3
logger = logging.getLogger(__name__)


class MockOutboundAdapter:
    """Local simulation only; these methods do not contact external services."""

    def __init__(self) -> None:
        self.work_orders: list[dict] = []
        self.citizen_messages: list[dict] = []

    def send_work_order(self, payload: dict) -> None:
        self.work_orders.append(dict(payload))

    def send_citizen_message(self, payload: dict) -> None:
        self.citizen_messages.append(dict(payload))


def enqueue_event(
    session: Session,
    grievance: Grievance,
    event_type: str,
    idempotency_key: str,
    payload: dict,
) -> OutboxEvent:
    event = session.scalar(
        select(OutboxEvent).where(OutboxEvent.idempotency_key == idempotency_key)
    )
    if event is not None:
        return event
    event = OutboxEvent(
        grievance_id=grievance.id,
        event_type=event_type,
        idempotency_key=idempotency_key,
        payload=payload,
        status="PENDING",
    )
    session.add(event)
    session.flush()
    return event


def dispatch_event(
    session: Session,
    event: OutboxEvent,
    adapter: MockOutboundAdapter,
) -> OutboxEvent:
    if event.status == "SENT":
        return event
    sender = {
        "WORK_ORDER": adapter.send_work_order,
        "CITIZEN_MESSAGE": adapter.send_citizen_message,
    }.get(event.event_type)
    if sender is None:
        event.status = "FAILED"
        event.last_error = "UnsupportedEventType"
        session.flush()
        return event

    for attempt in range(_MAX_DELIVERY_ATTEMPTS):
        event.attempts += 1
        try:
            sender(event.payload)
        except Exception as error:
            event.status = "FAILED"
            event.last_error = type(error).__name__[:80]
            session.flush()
            if attempt + 1 < _MAX_DELIVERY_ATTEMPTS:
                time.sleep(0.05 * (2 ** attempt))
        else:
            event.status = "SENT"
            event.last_error = None
            event.sent_at = datetime.now(timezone.utc)
            session.flush()
            return event
    return event


def assign_after_confirmation(
    session: Session,
    grievance: Grievance,
    category: Category | None,
    policy_result: dict,
    *,
    sentiment: str,
    adapter: MockOutboundAdapter,
) -> CaseAssignment | None:
    if category is None or not policy_result.get("department_id"):
        return None

    now = datetime.now(timezone.utc)
    sla_days = policy_result.get("sla_days")
    due_at = now + timedelta(days=sla_days) if isinstance(sla_days, int) else None
    priority = (
        "CRITICAL"
        if policy_result.get("urgent_alert")
        else str(category.default_priority or "NORMAL").upper()
    )
    assignment = CaseAssignment(
        grievance_id=grievance.id,
        department_id=policy_result["department_id"],
        assignee=policy_result.get("assignee"),
        priority=priority,
        sentiment=sentiment,
        policy_reason=policy_result["reason"],
        sla_days=sla_days,
        due_at=due_at,
        revision=1,
    )
    session.add(assignment)
    session.flush()

    if grievance.status == "SUBMITTED":
        transition_grievance(
            session,
            grievance,
            "ASSIGNED",
            actor="AI_SYSTEM",
            action="CASE_ASSIGNED",
            reasoning="Policy supplied a database-backed department and assignee.",
        )

    work_order = enqueue_event(
        session,
        grievance,
        "WORK_ORDER",
        f"case:{grievance.id}:assignment:{assignment.revision}:work-order",
        {
            "reference_no": grievance.reference_no,
            "department_id": assignment.department_id,
            "category_id": grievance.category_id,
            "priority": assignment.priority,
        },
    )
    citizen_message = enqueue_event(
        session,
        grievance,
        "CITIZEN_MESSAGE",
        f"case:{grievance.id}:assignment:{assignment.revision}:citizen-message",
        {
            "reference_no": grievance.reference_no,
            "channel": "EMAIL_WHATSAPP_SIMULATION",
            "message": "Your grievance was received and routed for review.",
        },
    )
    dispatch_event(session, work_order, adapter)
    dispatch_event(session, citizen_message, adapter)
    return assignment


def retry_event(
    session: Session,
    event: OutboxEvent,
    adapter: MockOutboundAdapter,
) -> OutboxEvent:
    if event.status == "SENT":
        return event
    event.status = "PENDING"
    event.last_error = None
    session.flush()
    return dispatch_event(session, event, adapter)


class ActionSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ActionRequest(ActionSchema):
    grievance_id: int = Field(gt=0)
    reference_no: str = Field(min_length=1, max_length=80)
    category_id: str | None = None
    department_id: str | None = None
    assignee: str | None = None
    sla_days: int | None = Field(default=None, gt=0)
    decision: Literal["AUTO_PATH", "ROUTE_TO_OFFICER", "HUMAN_REVIEW"]
    sensitive: bool
    approval_granted: bool = False
    urgent_alert: bool = False
    sentiment: Literal["positive", "neutral", "negative", "unknown"] = "unknown"
    policy_reason: str = Field(default="", max_length=500)


class ActionResult(ActionSchema):
    reference_no: str
    state: Literal[
        "EXECUTED", "PARTIAL_FAILURE", "PENDING_HUMAN_APPROVAL", "SKIPPED"
    ]
    department_id: str | None = None
    assignee: str | None = None
    action_codes: list[Literal["CASE_ASSIGNED", "WORK_ORDER", "CITIZEN_MESSAGE"]] = Field(
        default_factory=list
    )
    delivery_statuses: list[Literal["PENDING", "SENT", "FAILED"]] = Field(
        default_factory=list
    )
    approval_required: bool
    ai_can_close: Literal[False] = False
    explanation: str


class ActionAgent:
    """Executes only policy-authorized routine routing and notifications."""

    def execute(
        self,
        session: Session,
        grievance: Grievance,
        category: Category | None,
        request: ActionRequest,
        *,
        adapter: MockOutboundAdapter,
    ) -> ActionResult:
        if (
            grievance.id != request.grievance_id
            or grievance.reference_no != request.reference_no
            or grievance.category_id != request.category_id
        ):
            raise ValueError("Action request does not match the stored grievance.")

        if (
            (request.sensitive or request.decision == "HUMAN_REVIEW")
            and not request.approval_granted
        ):
            result = ActionResult(
                reference_no=grievance.reference_no,
                state="PENDING_HUMAN_APPROVAL",
                approval_required=True,
                explanation=(
                    "Sensitive or uncertain cases require an authorized human "
                    "review before routing actions are sent."
                ),
            )
            logger.info(
                "action_agent_waiting_for_approval",
                extra={"reference_no": grievance.reference_no, "reason": "HUMAN_REVIEW"},
            )
            return result

        if (
            category is None
            or not request.department_id
            or request.department_id != category.department_id
        ):
            return ActionResult(
                reference_no=grievance.reference_no,
                state="SKIPPED",
                approval_required=True,
                explanation="A valid database-backed department assignment is unavailable.",
            )

        assignment = assign_after_confirmation(
            session,
            grievance,
            category,
            {
                "decision": request.decision,
                "department_id": request.department_id,
                "assignee": request.assignee,
                "sla_days": request.sla_days,
                "urgent_alert": request.urgent_alert,
                "reason": request.policy_reason,
            },
            sentiment=request.sentiment,
            adapter=adapter,
        )
        if assignment is None:
            return ActionResult(
                reference_no=grievance.reference_no,
                state="SKIPPED",
                approval_required=True,
                explanation="The policy did not authorize a routable department.",
            )
        events = session.scalars(
            select(OutboxEvent).where(OutboxEvent.grievance_id == grievance.id)
        ).all()
        failed = any(event.status == "FAILED" for event in events)
        result = ActionResult(
            reference_no=grievance.reference_no,
            state="PARTIAL_FAILURE" if failed else "EXECUTED",
            department_id=assignment.department_id,
            assignee=assignment.assignee,
            action_codes=["CASE_ASSIGNED", *(event.event_type for event in events)],
            delivery_statuses=[event.status for event in events],
            approval_required=False,
            explanation=(
                "Authorized department routing completed; AI cannot close the case."
                if not failed
                else "Routing was recorded, but one or more simulated notifications failed."
            ),
        )
        logger.info(
            "action_agent_completed",
            extra={
                "state": result.state,
                "action_count": len(result.action_codes),
                "delivery_statuses": result.delivery_statuses,
            },
        )
        return result
