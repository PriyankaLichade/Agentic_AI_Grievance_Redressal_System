from datetime import date, datetime, timedelta, timezone

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.agents.predictive import PredictiveAgent, PredictiveRequest
from app.db.models import Base, Category, Grievance, History, PredictionAssessment


def _category(session, *, sla_days=4):
    session.add(Category(
        category_id="CAT-WATER",
        category="Water supply",
        subcategory="Supply interruption",
        department_id="DEPT-WATER",
        default_assignee="Water Officer",
        sla_days=sla_days,
        sensitive=False,
        identity_hiding=False,
        default_priority="NORMAL",
        auto_resolution_allowed=False,
    ))


def _grievance(session, category_id="CAT-WATER"):
    grievance = Grievance(
        reference_no="GRV-PREDICT-001",
        original_text="Water supply stopped in Ward 12.",
        language="English",
        category_id=category_id,
        location={"value": "Ward 12", "verified": True},
        status="SUBMITTED",
        sensitive=False,
        identity_hiding=False,
    )
    session.add(grievance)
    session.flush()
    return grievance


def test_prediction_uses_category_sla_and_discloses_no_history():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        _category(session)
        grievance = _grievance(session)
        result = PredictiveAgent().predict(session, PredictiveRequest(
            grievance_id=grievance.id,
            reference_no=grievance.reference_no,
            as_of=grievance.created_at + timedelta(days=1),
        ))
        assessment = session.scalar(select(PredictionAssessment))

    assert result.prediction_type == "RULE_BASELINE"
    assert result.baseline_source == "CATEGORY_SLA"
    assert result.expected_days == 4
    assert result.data_sufficiency == "NO_HISTORY"
    assert "not a trained" in result.limitations[0]
    assert result.risk_level == "Low"
    assert result.breach_risk_score == 0.125
    assert result.configured_sla_duration == 4
    assert result.remaining_sla_duration == 3
    assert result.estimated_resolution_duration == 4
    assert result.prediction_reasons
    assert result.recommended_action == "Continue monitoring."
    assert result.prediction_timestamp.tzinfo is not None
    assert assessment.reference_no == grievance.reference_no


def test_prediction_uses_historical_p80_and_flags_at_risk():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        _category(session, sla_days=10)
        for index, duration in enumerate((2, 3, 4), start=1):
            session.add(History(
                grievance_id=f"HIST-{index}",
                complaint_text="Water supply stopped.",
                category_id="CAT-WATER",
                taluka="",
                locality="Ward 12",
                submission_date=date(2025, 1, 1),
                resolution_date=date(2025, 1, 1) + timedelta(days=duration),
                status="RESOLVED",
                sensitive=False,
                identity_hiding=False,
                data={},
            ))
        grievance = _grievance(session)
        result = PredictiveAgent().predict(session, PredictiveRequest(
            grievance_id=grievance.id,
            reference_no=grievance.reference_no,
            as_of=grievance.created_at + timedelta(days=3.5),
        ))

    assert result.baseline_source == "HISTORICAL_P80"
    assert result.historical_sample_size == 3
    assert result.expected_days == 4
    assert result.risk_state == "AT_RISK"
    assert result.risk_level == "High"
    assert result.breach_risk_score == 0.85
    assert result.escalation_recommended is True
    assert result.human_review_required is True


def test_prediction_returns_unknown_when_no_sla_source_exists():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        grievance = _grievance(session, category_id=None)
        result = PredictiveAgent().predict(session, PredictiveRequest(
            grievance_id=grievance.id,
            reference_no=grievance.reference_no,
            as_of=datetime.now(timezone.utc),
        ))

    assert result.risk_state == "UNKNOWN"
    assert result.baseline_source == "NO_DATA"
    assert result.expected_days is None
    assert result.human_review_required is True
    assert result.risk_level == "Medium"
    assert result.breach_risk_score == 0.5
