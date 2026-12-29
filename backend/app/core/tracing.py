import logging
import os
import re
from collections.abc import Sequence
from typing import Any

from app.core import config

logger = logging.getLogger(__name__)

os.environ["LANGFUSE_OBSERVE_DECORATOR_IO_CAPTURE_ENABLED"] = "false"

_STAGE_HANDOFFS = {
    "Intake": "Verification",
    "Verification": "Retrieval",
    "Retrieval": "Grouping",
    "Grouping": "Policy",
    "Case Memory": "Policy",
    "Policy": "Decision",
    "Decision": "Action",
    "Action": "Prediction",
    "Prediction": "COMPLETE",
}
_SAFE_REASONS = {
    "IMMEDIATE_DANGER": "Immediate danger signal requires human review.",
    "SENSITIVE_MATTER": "Sensitive matter requires human review.",
    "SAFETY_SIGNAL": "Safety signal requires human review.",
    "VERIFICATION_REVIEW": "Complaint verification checks require human review.",
    "POLICY_GATE": "Category or confidence requires human review.",
    "OFFICER_ROUTE": "Category requires officer handling.",
    "AUTO_PATH": "Eligible for automated routing; closure remains disabled.",
    "DUPLICATE": "Potential duplicate requires officer review.",
    "LOCATION_UNVERIFIED": "Location is unverified; automatic grouping is disabled.",
    "ACTION_COMPLETED": "Configured actions completed.",
    "ACTION_FAILED": "A configured action failed.",
    "ACTION_SKIPPED": "No action was available for this case.",
    "ACTION_PENDING_APPROVAL": "Routing is waiting for authorized human approval.",
}
_ERROR_CODES = {
    "LLM_UNAVAILABLE",
    "INTERNAL_ERROR",
    "OUTBOUND_ERROR",
    "OUTBOUND_TIMEOUT",
    "EMBEDDING_UNAVAILABLE",
    "CASE_MEMORY_UNAVAILABLE",
    "LANGFUSE_UNAVAILABLE",
}
_DECISIONS = {"AUTO_PATH", "ROUTE_TO_OFFICER", "HUMAN_REVIEW"}
_DUPLICATE_STATUSES = {
    "GROUPED",
    "OFFICER_REVIEW",
    "SUGGESTED",
    "NEW_INCIDENT",
    "EXCLUDED_SENSITIVE",
}
_VERIFICATION_STATUSES = {"VERIFIED", "NEEDS_INFORMATION", "HUMAN_REVIEW"}
_VERIFICATION_REASONS = {
    "SAFETY_SIGNAL",
    "PRIVACY_IDENTIFIER_PRESENT",
    "ATTACHMENT_REVIEW_REQUIRED",
    "REQUIRED_INFORMATION_MISSING",
    "UNDERSTANDING_CONFIDENCE_LOW",
}
_RETRIEVAL_CODES = {
    "ROUTE_TO_DEPARTMENT",
    "SLA_REFERENCE",
    "PAST_RESOLUTION",
}
_ACTION_CODES = {
    "CASE_ASSIGNED",
    "WORK_ORDER",
    "CITIZEN_MESSAGE",
}
_SAFETY_CODES = {
    "SELF_HARM",
    "VIOLENCE_THREAT",
    "IMMEDIATE_DANGER",
    "SENSITIVE_HARASSMENT",
    "SENSITIVE_DISCRIMINATION",
    "SENSITIVE_ABUSE",
    "SENSITIVE_CHILD_PROTECTION",
    "SENSITIVE_CORRUPTION",
    "SENSITIVE_PRIVATE_HEALTH",
    "LLM_DANGER",
    "LLM_DANGER_UNVERIFIED",
    "LLM_SENSITIVE",
    "LLM_SENSITIVE_UNVERIFIED",
}
_POLICY_RULE_CODES = {
    "SAFETY_SIGNAL",
    "IMMEDIATE_DANGER",
    "SENSITIVE_MATTER",
    "CATEGORY_SENSITIVE",
    "IDENTITY_HIDING",
    "CATEGORY_UNKNOWN",
    "CONFIDENCE_MISSING",
    "CONFIDENCE_INVALID",
    "CONFIDENCE_BELOW_THRESHOLD",
    "VERIFICATION_REVIEW",
    "CRITICAL_PRIORITY",
    "AUTO_RESOLUTION_DISABLED",
}
_STAGE_STATUSES = {
    "Intake": {"COMPLETED", "LLM_FAILED"},
    "Verification": _VERIFICATION_STATUSES,
    "Retrieval": {"RETRIEVED", "NO_RESULTS", "PARTIAL"},
    "Grouping": _DUPLICATE_STATUSES,
    "Prediction": {"ON_TRACK", "AT_RISK", "BREACHED", "UNKNOWN"},
    "Case Memory": {
        "GROUPED",
        "OFFICER_REVIEW",
        "SUGGESTED",
        "NEW_INCIDENT",
        "EXCLUDED_SENSITIVE",
        "MATCHED",
        "SKIPPED_SENSITIVE",
    },
    "Policy": {"COMPLETED"},
    "Decision": {"AUTO_PATH", "ROUTE_TO_OFFICER", "HUMAN_REVIEW"},
    "Action": {
        "COMPLETED",
        "FAILED",
        "SKIPPED",
        "SKIPPED_SENSITIVE",
        "ESCALATED",
        "PENDING_APPROVAL",
    },
}
_LANGUAGES = {"english", "hindi", "marathi", "romanised"}
_CODE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,99}\Z")


def _get_langfuse_client():
    if not has_langfuse_credentials():
        return None
    try:
        from langfuse import get_client

        return get_client()
    except Exception as error:
        logger.warning(
            "Langfuse client initialization failed (%s); tracing is disabled.",
            type(error).__name__,
        )
        return None


def has_langfuse_credentials() -> bool:
    return bool(
        os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    )


def _safe_model(value: Any) -> str | None:
    if isinstance(value, str) and _CODE_PATTERN.fullmatch(value):
        return value
    return None


def _safe_latency(value: Any) -> int | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0, min(int(value), 86_400_000))
    return None


def _safe_reason_code(value: Any) -> str | None:
    return value if isinstance(value, str) and value in _SAFE_REASONS else None


def _safe_error_code(value: Any) -> str | None:
    return value if isinstance(value, str) and value in _ERROR_CODES else None


def _safe_stage_metadata(
    name: str,
    values: dict[str, Any],
    *,
    sensitive: bool,
    public_synthetic: bool,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "handoff_to": _STAGE_HANDOFFS[name],
    }
    status = values.get("status")
    if isinstance(status, str) and status in _STAGE_STATUSES[name]:
        metadata["status"] = status
    latency = _safe_latency(values.get("latency_ms"))
    if latency is not None:
        metadata["latency_ms"] = latency
    error_code = _safe_error_code(values.get("error_code"))
    if error_code:
        metadata["error_code"] = error_code

    if name == "Intake":
        language = values.get("language")
        if isinstance(language, str) and language.casefold() in _LANGUAGES:
            metadata["language_code"] = language.casefold()
        category_code = _safe_model(values.get("category_code"))
        if category_code:
            metadata["category_code"] = category_code
        safety_codes = values.get("safety_codes")
        if isinstance(safety_codes, (list, tuple)):
            metadata["safety_codes"] = [
                code for code in safety_codes
                if isinstance(code, str) and code in _SAFETY_CODES
            ][:32]
        models = values.get("models")
        if isinstance(models, (list, tuple)):
            metadata["models"] = [
                model for model in (_safe_model(value) for value in models)
                if model
            ][:4]
        attempts = values.get("attempts")
        if isinstance(attempts, int) and not isinstance(attempts, bool):
            metadata["attempts"] = max(0, min(attempts, 100))

    elif name == "Verification":
        metadata["human_review_required"] = bool(values.get("human_review_required"))
        evidence_status = values.get("evidence_status")
        if evidence_status in {"NOT_PROVIDED", "METADATA_ONLY", "METADATA_INVALID"}:
            metadata["evidence_status"] = evidence_status
        reasons = values.get("reason_codes")
        if isinstance(reasons, (list, tuple)):
            metadata["reason_codes"] = [
                reason for reason in reasons
                if isinstance(reason, str) and reason in _VERIFICATION_REASONS
            ][:16]
        confidence = values.get("confidence")
        if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
            if 0 <= confidence <= 1:
                metadata["confidence"] = round(float(confidence), 4)

    elif name == "Retrieval":
        matching_mode = values.get("matching_mode")
        if matching_mode in {"E5_EMBEDDING", "LEXICAL_FALLBACK", "POLICY_ONLY"}:
            metadata["matching_mode"] = matching_mode
        source_count = values.get("source_count")
        if isinstance(source_count, int) and not isinstance(source_count, bool):
            metadata["source_count"] = max(0, min(source_count, 100))
        codes = values.get("recommendation_codes")
        if isinstance(codes, (list, tuple)):
            metadata["recommendation_codes"] = [
                code for code in codes
                if isinstance(code, str) and code in _RETRIEVAL_CODES
            ][:16]

    elif name in {"Case Memory", "Grouping"}:
        duplicate_status = values.get("duplicate_status")
        if isinstance(duplicate_status, str) and duplicate_status in _DUPLICATE_STATUSES:
            metadata["duplicate_status"] = duplicate_status
        matching_mode = values.get("matching_mode")
        if matching_mode in {"E5_EMBEDDING", "LEXICAL_FALLBACK"}:
            metadata["matching_mode"] = matching_mode
        model = _safe_model(values.get("model"))
        if model:
            metadata["model"] = model
        reason_code = _safe_reason_code(values.get("reason_code"))
        if reason_code:
            metadata["reason_code"] = reason_code
            metadata["safe_reason"] = _SAFE_REASONS[reason_code]
        if not sensitive:
            case_id = values.get("case_id")
            if isinstance(case_id, int) and not isinstance(case_id, bool) and case_id > 0:
                metadata["retrieved_case_ids"] = [str(case_id)]
            elif (
                public_synthetic
                and isinstance(case_id, str)
                and case_id.startswith("SYNTH-")
                and _CODE_PATTERN.fullmatch(case_id)
            ):
                metadata["retrieved_case_ids"] = [case_id]
            score = values.get("score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                if 0 <= score <= 1:
                    metadata["retrieved_scores"] = [round(float(score), 4)]

    elif name in {"Policy", "Decision"}:
        decision = values.get("decision")
        if isinstance(decision, str) and decision in _DECISIONS:
            metadata["decision"] = decision
        matched_rules = values.get("matched_rules")
        if isinstance(matched_rules, (list, tuple)):
            metadata["matched_rule_codes"] = [
                rule for rule in matched_rules
                if isinstance(rule, str) and rule in _POLICY_RULE_CODES
            ][:32]
        reason_code = _safe_reason_code(values.get("reason_code"))
        if reason_code:
            metadata["reason_code"] = reason_code
            metadata["safe_reason"] = _SAFE_REASONS[reason_code]
        model = _safe_model(values.get("model"))
        if model:
            metadata["model"] = model
        if name == "Decision":
            outcome = values.get("outcome")
            if outcome in {"APPROVED_FOR_ROUTING", "HUMAN_REVIEW", "OFFICER_ROUTING"}:
                metadata["outcome"] = outcome

    elif name == "Action":
        action_codes = values.get("action_codes")
        if isinstance(action_codes, (list, tuple)):
            metadata["action_codes"] = [
                code for code in action_codes
                if isinstance(code, str) and code in _ACTION_CODES
            ][:8]
        event_statuses = values.get("event_statuses")
        if isinstance(event_statuses, (list, tuple)):
            metadata["event_statuses"] = [
                status for status in event_statuses
                if isinstance(status, str) and status in {"PENDING", "SENT", "FAILED"}
            ][:8]
        reason_code = _safe_reason_code(values.get("reason_code"))
        if reason_code:
            metadata["reason_code"] = reason_code
            metadata["safe_reason"] = _SAFE_REASONS[reason_code]

    elif name == "Prediction":
        baseline_source = values.get("baseline_source")
        if baseline_source in {"HISTORICAL_P80", "CATEGORY_SLA", "NO_DATA"}:
            metadata["baseline_source"] = baseline_source
        sample_size = values.get("historical_sample_size")
        if isinstance(sample_size, int) and not isinstance(sample_size, bool):
            metadata["historical_sample_size"] = max(0, min(sample_size, 100000))
        sufficiency = values.get("data_sufficiency")
        if sufficiency in {"NO_HISTORY", "LIMITED", "HISTORICAL_SAMPLE"}:
            metadata["data_sufficiency"] = sufficiency
        metadata["escalation_recommended"] = bool(
            values.get("escalation_recommended")
        )
        expected_days = values.get("expected_days")
        if isinstance(expected_days, (int, float)) and not isinstance(expected_days, bool):
            if 0 <= expected_days <= 3650:
                metadata["expected_days"] = round(float(expected_days), 2)

    return metadata


def _emit_trace(
    scenario: str,
    stages: Sequence[tuple[str, dict[str, Any]]],
    *,
    sensitive: bool,
    public_synthetic: bool,
) -> str | None:
    if any(name not in _STAGE_HANDOFFS for name, _ in stages):
        raise ValueError("Trace contains an unsupported stage.")

    client = _get_langfuse_client()
    if client is None:
        return None

    try:
        with client.start_as_current_observation(
            as_type="span",
            name="grievance-redressal",
        ) as root:
            root.update(metadata={
                "schema_version": 1,
                "scenario_code": scenario,
            })
            for name, values in stages:
                safe_metadata = _safe_stage_metadata(
                    name,
                    values,
                    sensitive=sensitive,
                    public_synthetic=public_synthetic,
                )
                with root.start_as_current_observation(
                    as_type="span",
                    name=name,
                ) as observation:
                    observation.update(metadata=safe_metadata)
            if public_synthetic:
                root.set_trace_as_public()
            trace_id = client.get_current_trace_id()
        return trace_id
    except Exception as error:
        logger.warning(
            "Langfuse trace export failed (%s); continuing without telemetry.",
            type(error).__name__,
        )
        return None


def emit_grievance_trace(
    stages: Sequence[tuple[str, dict[str, Any]]],
    *,
    sensitive: bool,
) -> str | None:
    return _emit_trace(
        "GRIEVANCE",
        stages,
        sensitive=sensitive,
        public_synthetic=False,
    )


def emit_synthetic_public_trace(
    scenario: str,
    stages: Sequence[tuple[str, dict[str, Any]]],
    *,
    sensitive: bool = False,
) -> str | None:
    if scenario not in {
        "SYNTHETIC_ROUTINE_AUTO_PATH",
        "SYNTHETIC_SENSITIVE_REVIEW",
        "SYNTHETIC_DUPLICATE_ESCALATION",
    }:
        raise ValueError("Only the three defined synthetic scenarios can be public.")
    return _emit_trace(
        scenario,
        stages,
        sensitive=sensitive,
        public_synthetic=True,
    )


def configured_model_labels() -> list[str]:
    return [
        f"{provider}/{config.GROQ_MODEL if provider == 'groq' else config.GEMINI_MODEL}"
        for provider in config.LLM_PROVIDER_ORDER
    ]


def flush_langfuse() -> bool:
    client = _get_langfuse_client()
    if client is None:
        return False
    try:
        client.flush()
    except Exception as error:
        logger.warning(
            "Langfuse flush failed (%s); continuing without telemetry.",
            type(error).__name__,
        )
        return False
    return True
