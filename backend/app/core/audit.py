from collections.abc import Sequence
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.core.masking import mask_text
from app.db.models import AuditLog

_AI_AUDIT_REASON_CODES = frozenset({
    "SAFETY_SIGNAL",
    "IMMEDIATE_DANGER",
    "SENSITIVE_MATTER",
    "CATEGORY_SENSITIVE",
    "IDENTITY_HIDING",
    "CATEGORY_UNKNOWN",
    "CONFIDENCE_MISSING",
    "CONFIDENCE_INVALID",
    "CONFIDENCE_BELOW_THRESHOLD",
    "CRITICAL_PRIORITY",
    "AUTO_RESOLUTION_DISABLED",
})


def write_ai_audit(
    session: Session,
    action: str,
    confidence: float | None,
    reason_codes: Sequence[str],
    *,
    model: str | None = "rules",
    reference_no: str | None = None,
) -> AuditLog:
    """Stage an AI_SYSTEM audit entry; the caller owns committing the transaction."""
    if isinstance(reason_codes, str):
        raise ValueError("AI audit reasons must be stable policy rule codes.")
    codes = tuple(dict.fromkeys(reason_codes))
    if any(code not in _AI_AUDIT_REASON_CODES for code in codes):
        raise ValueError("AI audit reasons must be stable policy rule codes.")
    short_reason = f"POLICY_RULES:{','.join(codes) if codes else 'NONE'}"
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
