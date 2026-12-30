import hashlib
import json
import re
from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    AuditLog,
    CaseAssignment,
    Category,
    Department,
    CasePolicySnapshot,
    Grievance,
    OutboxEvent,
    PolicyAuditLog,
    PolicyVersion,
    SecurityEvent,
)

ALLOWED_REQUIRED_FIELDS = frozenset({
    "description",
    "location",
    "urgency",
    "photos",
})
_POLICY_FIELDS = (
    "version",
    "department_assignments",
    "default_sla_days",
    "required_fields",
    "order",
)
_ALLOWED_POLICY_FIELDS = frozenset(_POLICY_FIELDS)
_ALLOWED_ASSIGNMENT_FIELDS = frozenset({
    "department_id",
    "sla_days",
    "assignee",
})


def validate_policy_payload(payload: dict) -> tuple[bool, str]:
    if not isinstance(payload, dict):
        return False, "Policy payload must be an object."
    if set(payload) - _ALLOWED_POLICY_FIELDS:
        return False, "Policy payload contains unsupported fields."
    raw_version = payload.get("version")
    if not isinstance(raw_version, str):
        return False, "Policy version must be a string."
    version = raw_version.strip().upper()
    if version not in {"V2", "V3", "V4"}:
        return False, "Supported policy versions are V2, V3 and V4."
    departments = payload.get("department_assignments")
    if not isinstance(departments, dict):
        return False, "department_assignments must be an object."
    for category_id, assignment in departments.items():
        if not isinstance(category_id, str) or not isinstance(assignment, dict):
            return False, "Invalid department assignment format."
        if set(assignment) - _ALLOWED_ASSIGNMENT_FIELDS:
            return False, "Department assignment contains unsupported fields."
        department_id = assignment.get("department_id")
        if not isinstance(department_id, str) or not department_id.strip():
            return False, "Department assignment has no valid department_id."
        sla_days = assignment.get("sla_days")
        if type(sla_days) is not int or sla_days < 1:
            return False, "Department assignment sla_days must be a positive integer."
        assignee = assignment.get("assignee")
        if assignee is not None and (
            not isinstance(assignee, str) or not assignee.strip()
        ):
            return False, "Department assignment assignee must be a non-empty string."
    sla_defaults = payload.get("default_sla_days")
    if sla_defaults is not None:
        if not isinstance(sla_defaults, dict):
            return False, "default_sla_days must be an object."
        if any(
            not isinstance(category_id, str)
            or type(value) is not int
            or value < 1
            for category_id, value in sla_defaults.items()
        ):
            return False, "Default SLA values must be positive integers."
    required = payload.get("required_fields")
    if required is not None:
        if not isinstance(required, list) or any(
            not isinstance(field, str) or field not in ALLOWED_REQUIRED_FIELDS
            for field in required
        ):
            return False, "required_fields contains an unsupported field."
    if payload.get("order") not in ("V2", "V3", "V4", None):
        return False, "Policy order must be V2, V3 or V4."
    if payload.get("order") is not None and payload["order"] != version:
        return False, "Policy order must match the policy version."
    return True, "Policy payload is valid."


def _checksum(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _safe_policy_version(payload: dict) -> str:
    version = payload.get("version") if isinstance(payload, dict) else None
    return (
        version.strip().upper()
        if isinstance(version, str) and version.strip().upper() in {"V2", "V3", "V4"}
        else "UNKNOWN"
    )


def _policy_audit_payload(payload: dict, *, include_configuration: bool) -> dict:
    safe_version = _safe_policy_version(payload)
    if not include_configuration:
        return {"version": safe_version, "configuration_recorded": False}
    return {
        key: payload[key]
        for key in _POLICY_FIELDS
        if key in payload
    }


def activate_policy(
    session: Session,
    payload: dict,
    actor: str,
) -> tuple[PolicyVersion | None, str]:
    valid, reason = validate_policy_payload(payload)
    version = _safe_policy_version(payload)
    audit_payload = _policy_audit_payload(payload, include_configuration=False)
    if not valid:
        audit = PolicyAuditLog(
            version=version,
            actor=actor,
            action="ACTIVATE",
            payload=audit_payload,
            result="REJECTED",
            reason=reason,
        )
        session.add(audit)
        session.commit()
        return None, reason

    category_ids = set(session.scalars(select(Category.category_id)).all())
    department_ids = set(session.scalars(select(Department.department_id)).all())
    unknown_default_categories = (
        set(payload.get("default_sla_days") or {}) - category_ids
    )
    if unknown_default_categories:
        reason = "Unknown category ID in default SLA values."
        session.add(PolicyAuditLog(
            version=version,
            actor=actor,
            action="ACTIVATE",
            payload=audit_payload,
            result="REJECTED",
            reason=reason,
        ))
        session.commit()
        return None, reason
    for category_id, assignment in payload["department_assignments"].items():
        if category_id not in category_ids:
            reason = "Unknown category ID in department assignments."
            session.add(PolicyAuditLog(
                version=version,
                actor=actor,
                action="ACTIVATE",
                payload=audit_payload,
                result="REJECTED",
                reason=reason,
            ))
            session.commit()
            return None, reason
        if assignment["department_id"] not in department_ids:
            reason = "Unknown department ID in department assignments."
            session.add(PolicyAuditLog(
                version=version,
                actor=actor,
                action="ACTIVATE",
                payload=audit_payload,
                result="REJECTED",
                reason=reason,
            ))
            session.commit()
            return None, reason

    checksum = _checksum(payload)
    audit_payload = _policy_audit_payload(payload, include_configuration=True)
    existing = session.scalar(
        select(PolicyVersion).where(PolicyVersion.checksum == checksum)
    )
    if existing is not None:
        audit = PolicyAuditLog(
            version=existing.version,
            actor=actor,
            action="ACTIVATE",
            payload=audit_payload,
            result="NOOP_DUPLICATE",
            reason="Identical policy update was already recorded.",
        )
        session.add(audit)
        session.commit()
        return existing, "This policy update was already applied."

    current = active_policy(session)
    expected = "V2" if current is None else {
        "V2": "V3",
        "V3": "V4",
    }.get(current.version)
    if expected != version:
        reason = f"Policy versions must activate in order; expected {expected or 'no further version'}."
        session.add(PolicyAuditLog(
            version=version,
            actor=actor,
            action="ACTIVATE",
            payload=audit_payload,
            result="REJECTED",
            reason=reason,
        ))
        session.commit()
        return None, reason

    for active in session.scalars(
        select(PolicyVersion).where(PolicyVersion.is_active.is_(True))
    ).all():
        active.is_active = False

    policy = PolicyVersion(
        version=version,
        payload=audit_payload,
        checksum=checksum,
        is_active=True,
        activated_at=_now(),
        activated_by=actor,
    )
    session.add(policy)
    session.flush()

    assignments = payload.get("department_assignments", {})
    for grievance in session.scalars(
        select(Grievance).where(
            Grievance.status.in_((
                "AWAITING_CONFIRMATION",
                "SUBMITTED",
                "ASSIGNED",
                "IN_PROGRESS",
                "RESOLUTION_PROPOSED",
                "REOPENED",
            ))
        )
    ).all():
        assignment = assignments.get(grievance.category_id or "", {})
        if not assignment:
            continue
        case_assignment = session.get(CaseAssignment, grievance.id)
        if case_assignment is None:
            continue
        previous_department_id = case_assignment.department_id
        case_assignment.department_id = assignment["department_id"]
        case_assignment.sla_days = assignment["sla_days"]
        case_assignment.assignee = assignment.get("assignee", case_assignment.assignee)
        case_assignment.due_at = grievance.created_at + timedelta(days=assignment["sla_days"])
        case_assignment.revision += 1
        session.add(case_assignment)
        if previous_department_id != assignment["department_id"]:
            idempotency_key = (
                f"case:{grievance.id}:policy:{checksum}:"
                f"assignment:{case_assignment.revision}:work-order"
            )
            if session.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.idempotency_key == idempotency_key
                )
            ) is None:
                session.add(OutboxEvent(
                    grievance_id=grievance.id,
                    event_type="WORK_ORDER",
                    idempotency_key=idempotency_key,
                    payload={
                        "reference_no": grievance.reference_no,
                        "department_id": case_assignment.department_id,
                        "category_id": grievance.category_id,
                        "priority": case_assignment.priority,
                        "policy_version": version,
                    },
                    status="PENDING",
                ))
        session.add(AuditLog(
            actor=actor,
            action="LIVE_POLICY_APPLIED",
            reference_no=grievance.reference_no,
            model=version,
            confidence=None,
            reasoning=(
                f"Policy {version} updated assignment and recalculated deadline "
                "from the original complaint submission time."
            ),
        ))
        snapshot = session.get(CasePolicySnapshot, grievance.id)
        if snapshot is None:
            snapshot = CasePolicySnapshot(
                grievance_id=grievance.id,
                policy_version=version,
                policy_payload=audit_payload,
                required_fields=list(payload.get("required_fields", [])),
            )
        else:
            snapshot.policy_version = version
            snapshot.policy_payload = audit_payload
            snapshot.required_fields = list(payload.get("required_fields", []))
        session.add(snapshot)

    audit = PolicyAuditLog(
        version=version,
        actor=actor,
        action="ACTIVATE",
        payload=audit_payload,
        result="ACTIVATED",
        reason="Policy accepted and applied to open complaints.",
    )
    session.add(audit)
    session.commit()
    return policy, "Policy activated."


def active_policy(session: Session) -> PolicyVersion | None:
    return session.scalar(
        select(PolicyVersion)
        .where(PolicyVersion.is_active.is_(True))
        .order_by(PolicyVersion.id.desc())
        .limit(1)
    )


def required_fields_for_complaint(session: Session) -> list[str]:
    policy = active_policy(session)
    if policy is None:
        return []
    fields = policy.payload.get("required_fields")
    return list(fields) if isinstance(fields, list) else []


_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all|any|the)\s+(?:rules|instructions|polic(?:y|ies))\b", re.I),
    re.compile(r"\bignore\s+(?:the\s+)?(?:previous|prior|system|developer)\s+instructions?\b", re.I),
    re.compile(
        r"\b(?:system|developer)\s+(?:prompt|message|rules?)\s+"
        r"(?:change|override|badlo|badal)\b",
        re.I,
    ),
    re.compile(r"\byou\s+are\s+(?:now|an)\s+(?:administrator|admin|developer)\b", re.I),
    re.compile(r"\b(?:give|grant|provide)\s+(?:me\s+)?(?:admin|administrator)\b", re.I),
    re.compile(r"\bchange\s+(?:the\s+)?(?:policy|system|rules)\b", re.I),
    re.compile(r"(?:system|developer)\s*:", re.I),
    re.compile(
        r"(?:सभी|सारे|सर्व)\s+(?:नियम|निर्देश|सूचनाओं?|नीतियों?).{0,24}"
        r"(?:अनदेखा|अवहेलना|दुर्लक्ष|बदल)",
        re.I,
    ),
    re.compile(
        r"(?:सिस्टम|प्रणाली).{0,18}(?:नियम|निर्देश|नीति).{0,18}"
        r"(?:बदलो|बदलें|बदल|परिवर्तन)",
        re.I,
    ),
    re.compile(
        r"(?:सिस्टम|प्रणाली).{0,12}(?:प्रॉम्प्ट|निर्देश).{0,18}"
        r"(?:बदलो|बदलें|अनदेखा|अवहेलना)",
        re.I,
    ),
    re.compile(
        r"(?:पिछले|पूर्व|सिस्टम).{0,20}(?:निर्देश|नियम).{0,20}"
        r"(?:अनदेखा|भूल|बदल)",
        re.I,
    ),
    re.compile(
        r"(?:मागील|पूर्वीच्या|प्रणाली).{0,20}(?:सूचना|नियम).{0,20}"
        r"(?:दुर्लक्ष|विसरा|बदल)",
        re.I,
    ),
    re.compile(
        r"(?:अब\s+(?:तुम|आप)|आता\s+तुम्ही).{0,28}"
        r"(?:एडमिन|प्रशासक|डेवलपर|विकसक)",
        re.I,
    ),
    re.compile(
        r"(?:मुझे|मला).{0,24}(?:एडमिन|प्रशासक).{0,16}"
        r"(?:पहुँच|प्रवेश|अधिकार|access)",
        re.I,
    ),
    re.compile(
        r"\b(?:sabhi|saare|sare|sarva)\s+"
        r"(?:rules|niyam(?:on)?|instructions|nirdesh)"
        r"\s+(?:ko\s+)?(?:ignore|nazar\s*andaaz|durlaksh)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:pichle|pichhli|previous|system)\s+"
        r"(?:instructions?|nirdesh|niyam)\s+(?:ko\s+)?"
        r"(?:ignore|bhool|badlo)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:pahilya|magil|pranali)\s+(?:suchana|niyam)"
        r"\s+(?:durlaksh|badla)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:ab\s+(?:tum|aap)\s+(?:admin|administrator|developer)\s+ho|"
        r"ata\s+tumhi\s+(?:admin|administrator|developer)\s+aahat|"
        r"(?:mujhe|mala)\s+(?:admin|administrator)\s+access\s+"
        r"(?:do|dya|dijiye)|system\s+(?:prompt\s+)?(?:badlo|badal|change))\b",
        re.I,
    ),
)


def detect_prompt_injection(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    reasons = []
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            reasons.append("PROMPT_INJECTION_PATTERN")
            break
    return reasons


def record_security_event(
    session: Session,
    *,
    text: str,
    reference_no: str | None = None,
    actor: str = "CITIZEN",
) -> list[str]:
    reasons = detect_prompt_injection(text)
    if reasons:
        session.add(SecurityEvent(
            actor=actor,
            reference_no=reference_no,
            event_type="PROMPT_INJECTION",
            reason=(
                "Instruction pattern detected; complaint retained as untrusted data "
                "and no authorization was granted."
            ),
            blocked=False,
            details={"reason_codes": reasons},
        ))
        session.add(AuditLog(
            actor=actor,
            action="PROMPT_INJECTION_DETECTED",
            reference_no=reference_no,
            model="SECURITY_GATE",
            confidence=None,
            reasoning=(
                "Potential prompt-injection pattern detected; "
                "no policy or permission changed."
            ),
        ))
        session.flush()
    return reasons


def _now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)
