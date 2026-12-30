"""Deterministic department/officer assignment using existing grievance models."""
import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.audit import write_action_audit
from app.core.sla import load_sla_reference_data
from app.db.models import (
    ActionExecution,
    AssignmentHistory,
    CaseAssignment,
    Category,
    Department,
    Grievance,
    OfficerProfile,
)

logger = logging.getLogger(__name__)


def _automatic_idempotency_key(grievance_id: int) -> str:
    return f"assignment:auto:{grievance_id}"


def _manual_idempotency_key(
    grievance_id: int,
    department_id: str,
    officer_username: str | None,
    reason: str,
) -> str:
    return (
        f"assignment:manual:{grievance_id}:{department_id}:"
        f"{officer_username or ''}:{reason}"
    )


def _workload(
    session: Session,
    workload_provider,
) -> dict[str, int]:
    try:
        if workload_provider is not None:
            return workload_provider(session)
        return load_sla_reference_data(session)[1]
    except Exception as error:
        logger.warning(
            "Officer workload unavailable (%s); falling back to username order.",
            type(error).__name__,
        )
        return {}


def _available_profiles(
    session: Session,
    department_id: str,
) -> list[OfficerProfile]:
    profiles = session.scalars(
        select(OfficerProfile)
        .where(
            OfficerProfile.department_id == department_id,
            OfficerProfile.is_active.is_(True),
            OfficerProfile.is_available.is_(True),
        )
        .order_by(OfficerProfile.username, OfficerProfile.id)
    ).all()
    return [
        profile
        for profile in profiles
        if profile.officer_user is None or profile.officer_user.is_active
    ]


def _select_officer(
    session: Session,
    department_id: str,
    workload_provider,
) -> OfficerProfile | None:
    profiles = _available_profiles(session, department_id)
    if not profiles:
        return None
    workloads = _workload(session, workload_provider)
    return min(
        profiles,
        key=lambda profile: (
            workloads.get(profile.username, 0),
            profile.username.casefold(),
            profile.id,
        ),
    )


def _manual_profile(
    session: Session,
    department_id: str,
    officer_username: str | None,
) -> OfficerProfile | None:
    if not officer_username:
        return None
    profile = session.scalar(
        select(OfficerProfile).where(
            func.lower(OfficerProfile.username) == officer_username.casefold()
        )
    )
    if profile is None or profile.department_id != department_id:
        return None
    return profile


def _history_for_revision(
    session: Session,
    grievance_id: int,
    revision: int,
) -> AssignmentHistory | None:
    return session.scalar(
        select(AssignmentHistory).where(
            AssignmentHistory.grievance_id == grievance_id,
            AssignmentHistory.revision == revision,
        )
    )


def assign_grievance(
    session: Session,
    grievance: Grievance,
    category: Category | None,
    policy_result: dict,
    *,
    sentiment: str = "unknown",
    assignment_type: str = "AUTO",
    actor: str = "AI_SYSTEM",
    reason: str = "",
    requested_department_id: str | None = None,
    requested_assignee: str | None = None,
    workload_provider=None,
) -> CaseAssignment | None:
    """Assign one current CaseAssignment and append one AssignmentHistory row."""
    if assignment_type not in {"AUTO", "MANUAL"}:
        raise ValueError("Assignment type must be AUTO or MANUAL.")

    if assignment_type == "AUTO":
        department_id = (
            policy_result.get("department_id")
            or (category.department_id if category else None)
        )
    else:
        department_id = requested_department_id
    if not department_id:
        return None
    department = session.get(Department, department_id)
    if department is None:
        raise ValueError("Responsible department does not exist.")

    sensitive_auto = (
        assignment_type == "AUTO"
        and bool(grievance.sensitive)
    )
    if assignment_type == "AUTO" and not sensitive_auto:
        profile = _select_officer(
            session,
            department_id,
            workload_provider,
        )
        officer_username = profile.username if profile else None
        officer_profile_id = profile.id if profile else None
    elif assignment_type == "MANUAL":
        profile = _manual_profile(
            session,
            department_id,
            requested_assignee,
        )
        officer_username = requested_assignee
        officer_profile_id = profile.id if profile else None
    else:
        profile = None
        officer_username = None
        officer_profile_id = None

    idempotency_key = (
        _automatic_idempotency_key(grievance.id)
        if assignment_type == "AUTO"
        else _manual_idempotency_key(
            grievance.id,
            department_id,
            officer_username,
            reason,
        )
    )
    existing_action = session.scalar(
        select(ActionExecution).where(
            ActionExecution.idempotency_key == idempotency_key
        )
    )
    if existing_action is not None:
        return session.get(CaseAssignment, grievance.id)

    existing = session.get(CaseAssignment, grievance.id)
    if (
        existing is not None
        and existing.department_id == department_id
        and existing.assignee == officer_username
    ):
        history = _history_for_revision(
            session,
            grievance.id,
            existing.revision,
        )
        if history is not None:
            return existing
        revision = existing.revision
        assignment = existing
        history_created = True
    else:
        revision = existing.revision + 1 if existing else 1
        assignment = existing or CaseAssignment(
            grievance_id=grievance.id,
            priority="NORMAL",
            sentiment=sentiment,
            policy_reason="",
            revision=revision,
        )
        assignment.department_id = department_id
        assignment.assignee = officer_username
        assignment.revision = revision
        history_created = True

    if assignment_type == "AUTO":
        priority = (
            "CRITICAL"
            if policy_result.get("urgent_alert")
            else str(category.default_priority or "NORMAL").upper()
            if category
            else "NORMAL"
        )
        sla_days = policy_result.get("sla_days")
        if not isinstance(sla_days, int) and category:
            sla_days = category.sla_days
        assignment.priority = priority
        assignment.sentiment = sentiment
        assignment.sla_days = sla_days
        assignment.due_at = (
            datetime.now(timezone.utc) + timedelta(days=sla_days)
            if isinstance(sla_days, int)
            else None
        )
    else:
        if policy_result.get("urgent_alert"):
            assignment.priority = "CRITICAL"
        elif policy_result.get("department_id") and category:
            assignment.priority = str(
                category.default_priority or "NORMAL"
            ).upper()
        elif existing:
            assignment.priority = existing.priority
        elif category:
            assignment.priority = str(
                category.default_priority or "NORMAL"
            ).upper()
        else:
            assignment.priority = "NORMAL"
        assignment.sentiment = sentiment
        sla_days = (
            policy_result.get("sla_days")
            or (category.sla_days if category else None)
            or (existing.sla_days if existing else None)
        )
        assignment.sla_days = sla_days
        assignment.due_at = (
            datetime.now(timezone.utc) + timedelta(days=sla_days)
            if isinstance(sla_days, int)
            else None
        )

    if sensitive_auto:
        assignment_reason = (
            reason
            or "Sensitive grievance requires human review; department assigned "
            "without automatic officer selection."
        )
    elif assignment_type == "AUTO" and officer_username is None:
        assignment_reason = (
            reason
            or "Department assigned; no active available officer was found."
        )
    elif assignment_type == "AUTO":
        assignment_reason = (
            reason
            or "Policy supplied department and available officer."
        )
    else:
        assignment_reason = reason or "Manual assignment updated by administrator."

    assignment.policy_reason = assignment_reason
    session.add(assignment)
    session.flush()

    if history_created:
        history = AssignmentHistory(
            grievance_id=grievance.id,
            department_id=department_id,
            officer_profile_id=officer_profile_id,
            officer_username=officer_username,
            assigned_by=actor,
            assignment_type=assignment_type,
            priority=assignment.priority,
            revision=revision,
            reason=assignment_reason,
        )
        session.add(history)

    action = ActionExecution(
        action_id=str(uuid.uuid4()),
        grievance_id=grievance.id,
        action_type="ASSIGNMENT",
        actor=actor,
        idempotency_key=idempotency_key,
        execution_status="SUCCESS",
        result={
            "department_id": department_id,
            "officer_username": officer_username,
            "officer_profile_id": officer_profile_id,
            "assignment_type": assignment_type,
            "revision": revision,
            "sensitive_department_only": sensitive_auto,
        },
        started_at=datetime.now(timezone.utc),
        completed_at=datetime.now(timezone.utc),
    )
    session.add(action)
    write_action_audit(
        session,
        actor,
        "AUTO_ASSIGNMENT_EXECUTED" if assignment_type == "AUTO"
        else "MANUAL_ASSIGNMENT_EXECUTED",
        grievance.reference_no,
        assignment_reason,
    )
    session.flush()
    return assignment
