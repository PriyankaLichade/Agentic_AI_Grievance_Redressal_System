"""Explainable SLA-risk baseline over category rules, history, and officer load."""

import logging
import time
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.sla import calculate_sla_metrics, effective_now
from app.db.models import (
    CaseAssignment,
    Category,
    Grievance,
    PredictionAssessment,
)

logger = logging.getLogger(__name__)


class PredictiveSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PredictiveRequest(PredictiveSchema):
    grievance_id: int = Field(gt=0)
    reference_no: str = Field(min_length=1, max_length=80)
    as_of: datetime | None = None


class PredictiveResult(PredictiveSchema):
    reference_no: str
    risk_state: Literal["ON_TRACK", "AT_RISK", "BREACHED", "UNKNOWN"]
    risk_level: Literal["Low", "Medium", "High", "Critical"]
    breach_risk_score: float = Field(ge=0, le=1)
    prediction_type: Literal["RULE_BASELINE"] = "RULE_BASELINE"
    prediction_method: Literal["RULE_BASELINE"] = "RULE_BASELINE"
    baseline_source: Literal["HISTORICAL_P80", "CATEGORY_SLA", "NO_DATA"]
    elapsed_days: float | None = Field(default=None, ge=0)
    expected_days: float | None = Field(default=None, ge=0)
    configured_sla_duration: float | None = Field(default=None, ge=0)
    remaining_sla_duration: float | None = Field(default=None, ge=0)
    estimated_resolution_duration: float | None = Field(default=None, ge=0)
    historical_sample_size: int = Field(ge=0)
    officer_load: int = Field(ge=0)
    data_sufficiency: Literal["NO_HISTORY", "LIMITED", "HISTORICAL_SAMPLE"]
    explanation: str
    prediction_reasons: list[str] = Field(default_factory=list)
    recommended_action: str
    prediction_timestamp: datetime
    escalation_recommended: bool
    human_review_required: bool
    limitations: list[str] = Field(default_factory=list)
    latency_ms: int = Field(ge=0)


class PredictiveAgent:
    """Produces a rule-based risk estimate and makes its data limits explicit."""

    def predict(
        self, session: Session, request: PredictiveRequest
    ) -> PredictiveResult:
        started_at = time.perf_counter()
        grievance = session.get(Grievance, request.grievance_id)
        if grievance is None or grievance.reference_no != request.reference_no:
            raise ValueError("Prediction requires an existing grievance reference.")

        metrics = calculate_sla_metrics(
            session,
            grievance,
            request.as_of or effective_now(session),
        )
        assignment = session.get(CaseAssignment, grievance.id)
        category = (
            session.get(Category, grievance.category_id)
            if grievance.category_id
            else None
        )
        configured_sla = (
            float(assignment.sla_days)
            if assignment and assignment.sla_days
            else float(category.sla_days)
            if category and category.sla_days
            else None
        )
        elapsed = metrics["elapsed_days"]
        expected = metrics["expected_days"]
        remaining = (
            max(0.0, expected - elapsed)
            if expected is not None and elapsed is not None
            else None
        )
        estimated_resolution = expected
        samples = metrics["historical_sample_size"]
        if metrics["expected_days"] is None:
            source: Literal["HISTORICAL_P80", "CATEGORY_SLA", "NO_DATA"] = "NO_DATA"
            sufficiency: Literal["NO_HISTORY", "LIMITED", "HISTORICAL_SAMPLE"] = "NO_HISTORY"
            explanation = (
                "No historical duration or configured category SLA is available; "
                "the system cannot estimate a deadline risk."
            )
        elif samples:
            source = "HISTORICAL_P80"
            sufficiency = "HISTORICAL_SAMPLE" if samples >= 20 else "LIMITED"
            explanation = (
                f"Expected duration uses the category 80th percentile from {samples} "
                f"resolved historical cases and current officer load {metrics['officer_load']}."
            )
        else:
            source = "CATEGORY_SLA"
            sufficiency = "NO_HISTORY"
            explanation = (
                "Expected duration uses the configured category SLA because no "
                "resolved historical sample is available."
            )

        limitations = [
            "This is a rule-based SLA baseline, not a trained delay-prediction model.",
            "Synthetic or small historical samples do not establish real-world accuracy.",
        ]
        if sufficiency == "NO_HISTORY":
            limitations.append("No resolved historical cases are available for calibration.")
        elif sufficiency == "LIMITED":
            limitations.append("The historical sample is small; treat the estimate cautiously.")

        risk_state = metrics["risk_state"]
        if risk_state == "BREACHED":
            risk_level = "Critical"
            breach_risk_score = 1.0
        elif risk_state == "UNKNOWN":
            risk_level = "Medium"
            breach_risk_score = 0.5
        elif expected is not None and elapsed is not None:
            ratio = elapsed / expected
            if ratio >= 0.95:
                risk_level = "Critical"
                breach_risk_score = 0.95
            elif ratio >= 0.85:
                risk_level = "High"
                breach_risk_score = 0.85
            elif ratio >= 0.60:
                risk_level = "Medium"
                breach_risk_score = 0.60
            else:
                risk_level = "Low"
                breach_risk_score = max(0.05, ratio * 0.5)
        else:
            risk_level = "Low"
            breach_risk_score = 0.0

        reasons = []
        if configured_sla is not None:
            reasons.append(f"Configured category/assignment SLA is {configured_sla:g} days.")
        if elapsed is not None:
            reasons.append(f"Elapsed time is {elapsed:.2f} days.")
        if remaining is not None:
            reasons.append(f"Remaining estimated time is {remaining:.2f} days.")
        if metrics["historical_sample_size"]:
            reasons.append(
                f"Historical P80 uses {metrics['historical_sample_size']} resolved cases."
            )
        if metrics["officer_load"]:
            reasons.append(f"Assigned officer load is {metrics['officer_load']} open cases.")
        if risk_state == "BREACHED":
            reasons.append("The estimated SLA duration has been exceeded.")
        elif risk_state == "UNKNOWN":
            reasons.append("The SLA source is unavailable.")
        elif remaining is not None and remaining <= 0:
            reasons.append("No estimated SLA time remains.")

        if risk_level == "Critical":
            recommended_action = "Escalate to the authorized supervisor immediately."
        elif risk_level == "High":
            recommended_action = "Alert the department supervisor and review intervention."
        elif risk_level == "Medium":
            recommended_action = "Notify the assigned officer and monitor closely."
        else:
            recommended_action = "Continue monitoring."

        result = PredictiveResult(
            reference_no=grievance.reference_no,
            risk_state=risk_state,
            risk_level=risk_level,
            breach_risk_score=round(breach_risk_score, 4),
            baseline_source=source,
            elapsed_days=metrics["elapsed_days"],
            expected_days=metrics["expected_days"],
            configured_sla_duration=configured_sla,
            remaining_sla_duration=remaining,
            estimated_resolution_duration=estimated_resolution,
            historical_sample_size=samples,
            officer_load=metrics["officer_load"],
            data_sufficiency=sufficiency,
            explanation=explanation,
            prediction_reasons=reasons,
            recommended_action=recommended_action,
            prediction_timestamp=datetime.now(timezone.utc),
            escalation_recommended=risk_state in {"AT_RISK", "BREACHED"},
            human_review_required=risk_state in {"AT_RISK", "BREACHED", "UNKNOWN"},
            limitations=limitations,
            latency_ms=max(0, round((time.perf_counter() - started_at) * 1000)),
        )
        session.add(PredictionAssessment(
            grievance_id=grievance.id,
            reference_no=grievance.reference_no,
            risk_state=result.risk_state,
            risk_level=result.risk_level,
            breach_risk_score=result.breach_risk_score,
            prediction_method=result.prediction_method,
            baseline_source=result.baseline_source,
            configured_sla_duration=result.configured_sla_duration,
            elapsed_days=result.elapsed_days,
            remaining_sla_duration=result.remaining_sla_duration,
            estimated_resolution_duration=result.estimated_resolution_duration,
            expected_days=result.expected_days,
            historical_sample_size=result.historical_sample_size,
            officer_load=result.officer_load,
            data_sufficiency=result.data_sufficiency,
            prediction_reasons=list(result.prediction_reasons),
            recommended_action=result.recommended_action,
            explanation=result.explanation,
            limitations=list(result.limitations),
            prediction_timestamp=result.prediction_timestamp,
        ))
        session.flush()
        logger.info(
            "predictive_agent_completed",
            extra={
                "risk_state": result.risk_state,
                "baseline_source": result.baseline_source,
                "historical_sample_size": result.historical_sample_size,
                "data_sufficiency": result.data_sufficiency,
                "risk_level": result.risk_level,
                "breach_risk_score": result.breach_risk_score,
                "latency_ms": result.latency_ms,
            },
        )
        return result
