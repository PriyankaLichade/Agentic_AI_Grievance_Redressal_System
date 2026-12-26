from sqlalchemy.orm import Session

from app.core.audit import write_action_audit
from app.db.models import Grievance

ALLOWED_TRANSITIONS = {
    "AWAITING_CONFIRMATION": {"CLOSED"},
    "SUBMITTED": {"ASSIGNED", "REOPENED", "CLOSED"},
    "ASSIGNED": {"IN_PROGRESS", "RESOLUTION_PROPOSED", "REOPENED", "CLOSED"},
    "IN_PROGRESS": {"ASSIGNED", "RESOLUTION_PROPOSED", "REOPENED", "CLOSED"},
    "RESOLUTION_PROPOSED": {"CLOSED", "REOPENED", "IN_PROGRESS"},
    "CLOSED": {"REOPENED"},
    "REOPENED": {"ASSIGNED", "IN_PROGRESS", "RESOLUTION_PROPOSED", "CLOSED"},
}


class InvalidStatusTransition(ValueError):
    pass


def transition_grievance(
    session: Session,
    grievance: Grievance,
    new_status: str,
    *,
    actor: str,
    action: str,
    reasoning: str = "",
) -> Grievance:
    allowed = ALLOWED_TRANSITIONS.get(grievance.status, set())
    if new_status not in allowed:
        raise InvalidStatusTransition(
            f"Cannot transition grievance from {grievance.status} to {new_status}."
        )

    previous_status = grievance.status
    grievance.status = new_status
    if new_status == "CLOSED":
        grievance.closed_by = actor
    elif new_status == "REOPENED":
        grievance.closed_by = None

    session.add(grievance)
    write_action_audit(
        session,
        actor,
        action,
        grievance.reference_no,
        reasoning or f"Status changed from {previous_status} to {new_status}.",
    )
    session.flush()
    return grievance
