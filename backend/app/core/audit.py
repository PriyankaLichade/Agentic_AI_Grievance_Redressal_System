from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.core.masking import mask_text
from app.db.models import AuditLog


def write_ai_audit(
    session: Session,
    action: str,
    confidence: float | None,
    reasoning: str,
    *,
    model: str | None = "rules",
    reference_no: str | None = None,
    complaint_text: str | None = None,
) -> AuditLog:
    """Stage an AI_SYSTEM audit entry; the caller owns committing the transaction."""
    short_reason = mask_text(reasoning.strip())[:120]
    if complaint_text:
        short_reason = f"{short_reason} | text: {mask_text(complaint_text)[:120]}"
    entry = AuditLog(
        actor="AI_SYSTEM",
        action=action,
        reference_no=mask_text(reference_no) if reference_no else None,
        model=model or "rules",
        confidence=confidence,
        reasoning=short_reason,
        timestamp=datetime.now(timezone.utc),
    )
    session.add(entry)
    session.flush()
    return entry


def write_action_audit(
    session: Session,
    actor: str,
    action: str,
    reference_no: str,
    reasoning: str,
) -> AuditLog:
    entry = AuditLog(
        actor=mask_text(actor)[:80],
        action=action[:80],
        reference_no=mask_text(reference_no)[:80],
        model=None,
        confidence=None,
        reasoning=mask_text(reasoning.strip())[:240],
        timestamp=datetime.now(timezone.utc),
    )
    session.add(entry)
    session.flush()
    return entry
