import math

import pytest

from app.agents.policy import evaluate_policy
from app.core import config


@pytest.fixture
def category():
    return {
        "category_id": "CAT-X",
        "department_id": "DEPT-X",
        "default_assignee": "Officer X",
        "sla_days": 5,
        "sensitive": False,
        "identity_hiding": False,
        "default_priority": "NORMAL",
        "auto_resolution_allowed": True,
    }


def evaluate(category_record, **overrides):
    args = {
        "category_id": "CAT-X",
        "confidence": 0.9,
        "complaint_text": "A routine issue.",
        "safety_flags": [],
        "category": category_record,
    }
    args.update(overrides)
    return evaluate_policy(**args)


def test_auto_path_returns_routing_data_but_never_closes(category):
    result = evaluate(category)

    assert result == {
        "decision": "AUTO_PATH",
        "sensitive": False,
        "identity_hiding": False,
        "urgent_alert": False,
        "department_id": "DEPT-X",
        "assignee": "Officer X",
        "sla_days": 5,
        "ai_can_close": False,
        "matched_rules": [],
        "reason": "Eligible for automated routing; closure remains disabled.",
    }


def test_any_upstream_safety_signal_forces_strict_review(category):
    result = evaluate(category, safety_flags=["UPSTREAM_SIGNAL"])

    assert result["decision"] == "HUMAN_REVIEW"
    assert result["sensitive"] is True
    assert result["identity_hiding"] is True
    assert result["urgent_alert"] is False
    assert "SAFETY_SIGNAL" in result["matched_rules"]


def test_sensitive_matter_flag_requires_review_without_emergency_alert(category):
    result = evaluate(category, safety_flags=["LLM_SENSITIVE"])

    assert result["decision"] == "HUMAN_REVIEW"
    assert result["sensitive"] is True
    assert result["identity_hiding"] is True
    assert result["urgent_alert"] is False
    assert "SENSITIVE_MATTER" in result["matched_rules"]


def test_self_harm_keyword_is_sensitive_but_not_by_itself_an_emergency(category):
    result = evaluate(category, complaint_text="I have been thinking about suicide.")

    assert result["decision"] == "HUMAN_REVIEW"
    assert result["urgent_alert"] is False
    assert "SENSITIVE_MATTER" in result["matched_rules"]


def test_keyword_safety_signal_forces_strict_review(category):
    result = evaluate(category, complaint_text="I am in danger.")

    assert result["decision"] == "HUMAN_REVIEW"
    assert result["urgent_alert"] is True
    assert result["sensitive"] is True
    assert "IMMEDIATE_DANGER" in result["matched_rules"]


def test_sensitive_category_requires_review_without_inheriting_identity_hiding(category):
    category["sensitive"] = True

    result = evaluate(category)

    assert result["decision"] == "HUMAN_REVIEW"
    assert result["sensitive"] is True
    assert result["identity_hiding"] is False
    assert "CATEGORY_SENSITIVE" in result["matched_rules"]


def test_identity_hiding_is_separate_from_routing(category):
    category["identity_hiding"] = True

    result = evaluate(category)

    assert result["decision"] == "AUTO_PATH"
    assert result["identity_hiding"] is True
    assert result["sensitive"] is False
    assert "IDENTITY_HIDING" in result["matched_rules"]


@pytest.mark.parametrize(
    ("category_id", "record"),
    [("missing", None), (None, None), ("CAT-X", { "category_id": "OTHER" })],
)
def test_unknown_or_missing_category_requires_safe_review(category_id, record):
    result = evaluate(
        record,
        category_id=category_id,
    )

    assert result["decision"] == "HUMAN_REVIEW"
    assert result["sensitive"] is True
    assert result["identity_hiding"] is True
    assert result["department_id"] is None
    assert "CATEGORY_UNKNOWN" in result["matched_rules"]


@pytest.mark.parametrize(
    ("confidence", "rule"),
    [
        (None, "CONFIDENCE_MISSING"),
        ("0.9", "CONFIDENCE_INVALID"),
        (-0.01, "CONFIDENCE_INVALID"),
        (1.01, "CONFIDENCE_INVALID"),
        (math.nan, "CONFIDENCE_INVALID"),
        (True, "CONFIDENCE_INVALID"),
        (0.79, "CONFIDENCE_BELOW_THRESHOLD"),
    ],
)
def test_missing_invalid_or_low_confidence_requires_review(category, confidence, rule):
    result = evaluate(category, confidence=confidence)

    assert result["decision"] == "HUMAN_REVIEW"
    assert rule in result["matched_rules"]


def test_disabled_auto_resolution_routes_to_officer(category):
    category["auto_resolution_allowed"] = False

    result = evaluate(category)

    assert result["decision"] == "ROUTE_TO_OFFICER"
    assert "AUTO_RESOLUTION_DISABLED" in result["matched_rules"]
    assert result["ai_can_close"] is False


def test_critical_priority_alerts_without_blocking_allowed_automation(category):
    category["default_priority"] = "critical"

    result = evaluate(category)

    assert result["decision"] == "AUTO_PATH"
    assert result["urgent_alert"] is True
    assert "CRITICAL_PRIORITY" in result["matched_rules"]


def test_stricter_safety_rule_cannot_be_overridden_by_automation(category):
    category["default_priority"] = "CRITICAL"

    result = evaluate(category, safety_flags=["SAFETY"])

    assert result["decision"] == "HUMAN_REVIEW"
    assert result["urgent_alert"] is True
    assert result["ai_can_close"] is False


def test_confidence_threshold_can_be_configured_by_environment(monkeypatch):
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.91")
    assert config._read_confidence_threshold() == 0.91


@pytest.mark.parametrize("value", ["not-a-number", "-0.1", "1.1"])
def test_invalid_confidence_threshold_is_reported(value, monkeypatch):
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", value)
    with pytest.raises(ValueError, match="CONFIDENCE_THRESHOLD"):
        config._read_confidence_threshold()
