"""Typed incident grouping agent over the existing duplicate assessment service."""

import logging
import time
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.agents.duplicates import assess_duplicate
from app.core.memory import EmbeddingProvider
from app.db.models import DuplicateAssessment, Grievance

logger = logging.getLogger(__name__)


class GroupingSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GroupingRequest(GroupingSchema):
    grievance_id: int = Field(gt=0)
    reference_no: str = Field(min_length=1, max_length=80)
    original_text: str = Field(min_length=1, max_length=10000)
    category_id: str | None = None
    location: dict = Field(default_factory=dict)
    created_at: datetime
    reported_incident_at: datetime | None = None
    reported_incident_time_precision: Literal[
        "unknown", "date", "approximate", "exact"
    ] = "unknown"
    sensitive: bool

    @classmethod
    def from_grievance(cls, grievance: Grievance) -> "GroupingRequest":
        return cls(
            grievance_id=grievance.id,
            reference_no=grievance.reference_no,
            original_text=grievance.original_text,
            category_id=grievance.category_id,
            location=grievance.location or {},
            created_at=grievance.created_at,
            reported_incident_at=grievance.reported_incident_at,
            reported_incident_time_precision=(
                grievance.reported_incident_time_precision
            ),
            sensitive=grievance.sensitive,
        )


class GroupingResult(GroupingSchema):
    grievance_id: int = Field(gt=0)
    reference_no: str
    status: Literal[
        "GROUPED", "OFFICER_REVIEW", "SUGGESTED", "NEW_INCIDENT",
        "EXCLUDED_SENSITIVE",
    ]
    match_type: Literal["EXACT", "SEMANTIC", "LEXICAL_FALLBACK", "NONE"]
    incident_id: int = Field(gt=0)
    matched_reference: str | None = None
    score: float = Field(
        ge=0,
        le=1,
        description="Heuristic similarity score; not a calibrated probability.",
    )
    score_kind: Literal["HEURISTIC_SIMILARITY"] = "HEURISTIC_SIMILARITY"
    meaning_score: float = Field(ge=0, le=1)
    location_score: float = Field(ge=0, le=1)
    time_score: float = Field(ge=0, le=1)
    location_verified: bool
    matching_mode: Literal[
        "E5_EMBEDDING", "LEXICAL_FALLBACK", "EXACT_TEXT", "SENSITIVE_EXCLUDED"
    ]
    human_review_required: bool
    reason: str
    complaint_preserved: Literal[True] = True
    processing_status: Literal["COMPLETED"] = "COMPLETED"


class GroupingAgent:
    """Links reports to incidents while preserving every grievance record."""

    def process(
        self,
        session: Session,
        request: GroupingRequest,
        *,
        embedder: EmbeddingProvider | None,
        embedding_error: str | None = None,
    ) -> GroupingResult:
        started_at = time.perf_counter()
        grievance = session.get(Grievance, request.grievance_id)
        if grievance is None or grievance.reference_no != request.reference_no:
            raise ValueError("Grouping requires an existing grievance reference.")
        if (
            grievance.category_id != request.category_id
            or grievance.original_text != request.original_text
            or grievance.location != request.location
            or grievance.reported_incident_at != request.reported_incident_at
            or grievance.reported_incident_time_precision
            != request.reported_incident_time_precision
            or grievance.sensitive != request.sensitive
        ):
            raise ValueError("Grouping input does not match the stored grievance.")

        assessment = self.assess_and_link(
            session,
            grievance,
            embedder=embedder,
            embedding_error=embedding_error,
        )
        matched = (
            session.get(Grievance, assessment.matched_grievance_id)
            if assessment.matched_grievance_id is not None
            else None
        )
        fallback = "LEXICAL FALLBACK" in (assessment.reason or "")
        result = GroupingResult(
            grievance_id=grievance.id,
            reference_no=grievance.reference_no,
            status=assessment.status,
            match_type=assessment.match_type,
            incident_id=assessment.incident_id,
            matched_reference=matched.reference_no if matched else None,
            score=assessment.score,
            meaning_score=assessment.meaning_score,
            location_score=assessment.location_score,
            time_score=assessment.time_score,
            location_verified=assessment.location_verified,
            matching_mode=(
                "SENSITIVE_EXCLUDED" if grievance.sensitive
                else "EXACT_TEXT" if assessment.match_type == "EXACT"
                else "LEXICAL_FALLBACK" if fallback or embedder is None
                else "E5_EMBEDDING"
            ),
            human_review_required=assessment.status in {
                "OFFICER_REVIEW", "SUGGESTED", "EXCLUDED_SENSITIVE",
            },
            reason=assessment.reason,
        )
        logger.info(
            "grouping_agent_completed",
            extra={
                "assessment_status": result.status,
                "matched_case": result.matched_reference is not None,
                "matching_mode": result.matching_mode,
                "human_review_required": result.human_review_required,
                "latency_ms": max(0, round((time.perf_counter() - started_at) * 1000)),
            },
        )
        return result

    @staticmethod
    def assess_and_link(
        session: Session,
        grievance: Grievance,
        *,
        embedder: EmbeddingProvider | None,
        embedding_error: str | None,
    ) -> DuplicateAssessment:
        """Use configured heuristic matching and preserve each grievance row."""
        return assess_duplicate(
            session,
            grievance,
            embedder=embedder,
            embedding_error=embedding_error,
        )
