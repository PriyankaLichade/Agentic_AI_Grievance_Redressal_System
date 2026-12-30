import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.status_transitions import transition_grievance
from app.core.assignment_engine import assign_grievance
from app.db.models import (
    CaseAssignment,
    Category,
    Grievance,
    OutboxEvent,
)

_MAX_DELIVERY_ATTEMPTS = 3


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
    if category is None or not (
        policy_result.get("department_id")
        or (category.department_id if category else None)
    ):
        return None
    assignment = assign_grievance(
        session,
        grievance,
        category,
        policy_result,
        sentiment=sentiment,
        assignment_type="AUTO",
        actor="AI_SYSTEM",
        reason=policy_result["reason"],
    )
    if assignment is None:
        return None

    if grievance.status == "SUBMITTED":
        transition_grievance(
            session,
            grievance,
            "ASSIGNED",
            actor="AI_SYSTEM",
            action="CASE_ASSIGNED",
            reasoning="Policy supplied a database-backed department and officer routing.",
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
