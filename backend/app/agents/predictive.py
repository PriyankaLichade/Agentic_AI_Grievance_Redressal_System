"""Explainable SLA-risk baseline over category rules, history, and officer load."""

import logging
import time
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.sla import calculate_sla_metrics, effective_now
from app.db.models import Grievance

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
    prediction_type: Literal["RULE_BASELINE"] = "RULE_BASELINE"
    baseline_source: Literal["HISTORICAL_P80", "CATEGORY_SLA", "NO_DATA"]
    elapsed_days: float | None = Field(default=None, ge=0)
    expected_days: float | None = Field(default=None, ge=0)
    historical_sample_size: int = Field(ge=0)
    officer_load: int = Field(ge=0)
    data_sufficiency: Literal["NO_HISTORY", "LIMITED", "HISTORICAL_SAMPLE"]
    explanation: str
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
        result = PredictiveResult(
            reference_no=grievance.reference_no,
            risk_state=risk_state,
            baseline_source=source,
            elapsed_days=metrics["elapsed_days"],
            expected_days=metrics["expected_days"],
            historical_sample_size=samples,
            officer_load=metrics["officer_load"],
            data_sufficiency=sufficiency,
            explanation=explanation,
            escalation_recommended=risk_state in {"AT_RISK", "BREACHED"},
            human_review_required=risk_state in {"AT_RISK", "BREACHED", "UNKNOWN"},
            limitations=limitations,
            latency_ms=max(0, round((time.perf_counter() - started_at) * 1000)),
        )
        logger.info(
            "predictive_agent_completed",
            extra={
                "risk_state": result.risk_state,
                "baseline_source": result.baseline_source,
                "historical_sample_size": result.historical_sample_size,
                "data_sufficiency": result.data_sufficiency,
                "latency_ms": result.latency_ms,
            },
        )
        return result
