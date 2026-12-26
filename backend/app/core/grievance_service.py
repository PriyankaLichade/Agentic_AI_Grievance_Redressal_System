from sqlalchemy.orm import Session

from app.db.models import Grievance
from app.core.status_transitions import transition_grievance

AI_SYSTEM = "AI_SYSTEM"
CONFIRMING_ACTORS = {"CITIZEN", "HUMAN_OFFICER"}


def close_grievance(
    session: Session,
    grievance: Grievance,
    actor: str,
    *,
    confirmed_by: str | None = None,
) -> Grievance:
    if actor == AI_SYSTEM:
        if grievance.sensitive:
            raise PermissionError("AI_SYSTEM cannot close a sensitive grievance")
        if confirmed_by not in CONFIRMING_ACTORS:
            raise PermissionError("AI_SYSTEM closure requires human or citizen confirmation")

    return transition_grievance(
        session,
        grievance,
        "CLOSED",
        actor=actor,
        action="GRIEVANCE_CLOSED",
        reasoning=f"Grievance closed by {actor}.",
    )
