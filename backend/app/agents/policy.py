import math
from collections.abc import Mapping, Sequence
from typing import Any

from app.core import config
from app.core.safety import has_immediate_danger, has_sensitive_matter, screen_text
from app.db.models import Category

_DECISION_STRENGTH = {
    "AUTO_PATH": 0,
    "ROUTE_TO_OFFICER": 1,
    "HUMAN_REVIEW": 2,
}


def _value(category: Category | Mapping[str, Any], name: str) -> Any:
    if isinstance(category, Mapping):
        return category.get(name)
    return getattr(category, name, None)


def _stricter(current: str, candidate: str) -> str:
    if _DECISION_STRENGTH[candidate] > _DECISION_STRENGTH[current]:
        return candidate
    return current


def _effective_safety_flags(
    complaint_text: str,
    safety_flags: Sequence[str] | None,
) -> list[str]:
    flags = [
        flag.strip()
        for flag in (safety_flags or ())
        if isinstance(flag, str) and flag.strip()
    ]
    flags.extend(screen_text(complaint_text))
    return flags


def _category_is_valid(
    category_id: str | None,
    category: Category | Mapping[str, Any] | None,
) -> bool:
    return (
        category is not None
        and isinstance(category_id, str)
        and bool(category_id)
        and _value(category, "category_id") == category_id
        and type(_value(category, "sensitive")) is bool
        and type(_value(category, "identity_hiding")) is bool
        and type(_value(category, "auto_resolution_allowed")) is bool
        and isinstance(_value(category, "sla_days"), int)
        and not isinstance(_value(category, "sla_days"), bool)
        and _value(category, "sla_days") > 0
    )


def requires_sensitive_review(
    category_id: str | None,
    complaint_text: str,
    safety_flags: Sequence[str] | None,
    category: Category | Mapping[str, Any] | None = None,
) -> bool:
    flags = _effective_safety_flags(complaint_text, safety_flags)
    return (
        bool(flags)
        or not _category_is_valid(category_id, category)
        or bool(_value(category, "sensitive"))
    )


def evaluate_policy(
    category_id: str | None,
    confidence: Any,
    complaint_text: str,
    safety_flags: Sequence[str] | None,
    category: Category | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate routing rules; category data is looked up and supplied by the caller."""
    flags = _effective_safety_flags(complaint_text, safety_flags)
    safety_detected = bool(flags)
    immediate_danger = has_immediate_danger(flags)
    sensitive_matter = has_sensitive_matter(flags)

    category_valid = _category_is_valid(category_id, category)

    matched_rules: list[str] = []
    decision = "AUTO_PATH"
    if safety_detected:
        decision = _stricter(decision, "HUMAN_REVIEW")
        matched_rules.append("SAFETY_SIGNAL")
    if immediate_danger:
        matched_rules.append("IMMEDIATE_DANGER")
    if sensitive_matter:
        matched_rules.append("SENSITIVE_MATTER")

    sensitive = safety_detected or not category_valid
    identity_hiding = safety_detected or not category_valid
    if category_valid:
        sensitive = sensitive or _value(category, "sensitive")
        identity_hiding = identity_hiding or _value(category, "identity_hiding")
        if _value(category, "sensitive"):
            decision = _stricter(decision, "HUMAN_REVIEW")
            matched_rules.append("CATEGORY_SENSITIVE")

    if identity_hiding:
        matched_rules.append("IDENTITY_HIDING")

    if not category_valid:
        decision = _stricter(decision, "HUMAN_REVIEW")
        matched_rules.append("CATEGORY_UNKNOWN")

    confidence_valid = (
        isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and 0 <= confidence <= 1
        and math.isfinite(confidence)
    )
    if confidence is None:
        decision = _stricter(decision, "HUMAN_REVIEW")
        matched_rules.append("CONFIDENCE_MISSING")
    elif not confidence_valid:
        decision = _stricter(decision, "HUMAN_REVIEW")
        matched_rules.append("CONFIDENCE_INVALID")
    elif confidence < config.CONFIDENCE_THRESHOLD:
        decision = _stricter(decision, "HUMAN_REVIEW")
        matched_rules.append("CONFIDENCE_BELOW_THRESHOLD")

    priority = _value(category, "default_priority") if category_valid else None
    if isinstance(priority, str) and priority.strip().upper() == "CRITICAL":
        matched_rules.append("CRITICAL_PRIORITY")
        urgent_alert = True
    else:
        urgent_alert = immediate_danger

    if category_valid and not _value(category, "auto_resolution_allowed"):
        decision = _stricter(decision, "ROUTE_TO_OFFICER")
        matched_rules.append("AUTO_RESOLUTION_DISABLED")

    if decision == "HUMAN_REVIEW":
        if immediate_danger:
            reason = "Immediate danger requires human review."
        elif sensitive_matter:
            reason = "Sensitive matter requires human review."
        elif safety_detected:
            reason = "Safety signal requires human review."
        else:
            reason = "Category or confidence requires human review."
    elif decision == "ROUTE_TO_OFFICER":
        reason = "Category requires officer handling."
    else:
        reason = "Eligible for automated routing; closure remains disabled."

    return {
        "decision": decision,
        "sensitive": sensitive,
        "identity_hiding": identity_hiding,
        "urgent_alert": urgent_alert,
        "department_id": _value(category, "department_id") if category_valid else None,
        "assignee": _value(category, "default_assignee") if category_valid else None,
        "sla_days": _value(category, "sla_days") if category_valid else None,
        "ai_can_close": False,
        "matched_rules": matched_rules,
        "reason": reason,
    }
