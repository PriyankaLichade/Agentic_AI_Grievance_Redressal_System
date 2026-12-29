"""Evidence-backed retrieval across configured policy and case-memory data."""

import logging
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.masking import mask_text
from app.core.memory import EmbeddingProvider, search_case_memory
from app.db.models import Category, Department

logger = logging.getLogger(__name__)


class RetrievalSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RetrievalRequest(RetrievalSchema):
    complaint_text: str = Field(min_length=1, max_length=10000)
    category_id: str | None = None
    sensitive: bool = False
    limit: int = Field(default=3, ge=1, le=10)


class EvidenceCitation(RetrievalSchema):
    citation_id: str = Field(min_length=1, max_length=180)
    source_type: Literal[
        "CATEGORY_POLICY", "DEPARTMENT_GUIDANCE", "HISTORICAL_CASE"
    ]
    title: str
    excerpt: str
    score: float | None = Field(default=None, ge=0, le=1)
    source_is_historical: bool = False


class RetrievalRecommendation(RetrievalSchema):
    code: Literal["ROUTE_TO_DEPARTMENT", "SLA_REFERENCE", "PAST_RESOLUTION"]
    text: str
    citations: list[str] = Field(min_length=1)


class RetrievalResult(RetrievalSchema):
    status: Literal["RETRIEVED", "NO_RESULTS", "PARTIAL"]
    matching_mode: Literal["E5_EMBEDDING", "LEXICAL_FALLBACK", "POLICY_ONLY"]
    evidence: list[EvidenceCitation] = Field(default_factory=list)
    recommendations: list[RetrievalRecommendation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    error_code: str | None = None
    latency_ms: int = Field(ge=0)


class RetrievalAgent:
    """Retrieves configured policy and historical evidence without inventing facts."""

    def retrieve(
        self,
        session: Session,
        request: RetrievalRequest,
        *,
        embedder: EmbeddingProvider | None,
        embedding_error: str | None = None,
    ) -> RetrievalResult:
        started_at = time.perf_counter()
        evidence: list[EvidenceCitation] = []
        recommendations: list[RetrievalRecommendation] = []
        limitations: list[str] = []
        error_code = None
        mode: Literal["E5_EMBEDDING", "LEXICAL_FALLBACK", "POLICY_ONLY"] = (
            "E5_EMBEDDING" if embedder is not None else "LEXICAL_FALLBACK"
        )

        category = self._category_policy(session, request.category_id)
        department = (
            session.get(Department, category.department_id)
            if category is not None and category.department_id
            else None
        )
        if category is not None:
            category_excerpt = self._category_excerpt(category)
            category_citation = EvidenceCitation(
                citation_id=f"category:{category.category_id}",
                source_type="CATEGORY_POLICY",
                title=f"Configured category: {category.category} / {category.subcategory}",
                excerpt=category_excerpt,
            )
            evidence.append(category_citation)
            if department is not None:
                recommendations.append(RetrievalRecommendation(
                    code="ROUTE_TO_DEPARTMENT",
                    text=(
                        f"Configured category ownership points to {department.department_name}; "
                        "an authorized officer remains responsible for the final assignment."
                    ),
                    citations=[category_citation.citation_id],
                ))
            if category.sla_days:
                recommendations.append(RetrievalRecommendation(
                    code="SLA_REFERENCE",
                    text=(
                        f"The configured service target for this category is "
                        f"{category.sla_days} days."
                    ),
                    citations=[category_citation.citation_id],
                ))

        department_excerpt = self._department_guidance(department)
        if department is not None and department_excerpt:
            evidence.append(EvidenceCitation(
                citation_id=f"department:{department.department_id}",
                source_type="DEPARTMENT_GUIDANCE",
                title=f"Department directory: {department.department_name}",
                excerpt=department_excerpt,
            ))

        if request.sensitive:
            limitations.append("Sensitive complaints are excluded from historical case retrieval.")
        elif request.category_id:
            if embedding_error:
                limitations.append("Semantic embedding unavailable; historical search uses lexical fallback.")
            try:
                matches = search_case_memory(
                    session,
                    request.complaint_text,
                    request.category_id,
                    embedder=embedder,
                    limit=request.limit,
                )
            except Exception as error:
                logger.warning(
                    "retrieval_case_memory_failed (%s)", type(error).__name__
                )
                matches = []
                error_code = "CASE_MEMORY_UNAVAILABLE"
                limitations.append("Historical case memory was unavailable for this request.")
            for match in matches:
                citation_id = f"{match['source_type']}:{match['case_id']}"[:180]
                evidence.append(EvidenceCitation(
                    citation_id=citation_id,
                    source_type="HISTORICAL_CASE",
                    title=f"Related historical case {match['case_id']}",
                    excerpt=mask_text(
                        f"{match['why_matched']} Resolution: {match['resolution']}"
                    )[:700],
                    score=match["score"],
                    source_is_historical=True,
                ))
                if match["resolution"] != "No resolution recorded.":
                    recommendations.append(RetrievalRecommendation(
                        code="PAST_RESOLUTION",
                        text=(
                            "A similar historical case has a recorded resolution. "
                            "Treat it as context for officer review, not a guaranteed outcome."
                        ),
                        citations=[citation_id],
                    ))

        if request.sensitive or not request.category_id:
            mode = "POLICY_ONLY"
        status: Literal["RETRIEVED", "NO_RESULTS", "PARTIAL"] = (
            "PARTIAL" if error_code else "RETRIEVED" if evidence else "NO_RESULTS"
        )
        result = RetrievalResult(
            status=status,
            matching_mode=mode,
            evidence=evidence,
            recommendations=recommendations,
            limitations=limitations,
            error_code=error_code,
            latency_ms=max(0, round((time.perf_counter() - started_at) * 1000)),
        )
        logger.info(
            "retrieval_agent_completed",
            extra={
                "status": result.status,
                "source_count": len(result.evidence),
                "recommendation_count": len(result.recommendations),
                "matching_mode": result.matching_mode,
                "latency_ms": result.latency_ms,
            },
        )
        return result

    @staticmethod
    def _category_policy(session: Session, category_id: str | None) -> Category | None:
        return session.get(Category, category_id) if category_id else None

    @staticmethod
    def _category_excerpt(category: Category) -> str:
        parts = [
            f"Category: {category.category}",
            f"Subcategory: {category.subcategory}",
            f"Configured SLA: {category.sla_days} days",
        ]
        if category.policy_note and category.policy_note.strip():
            parts.append(f"Policy note: {mask_text(category.policy_note.strip())[:400]}")
        return ". ".join(parts) + "."

    @staticmethod
    def _department_guidance(department: Department | None) -> str:
        if department is None or not isinstance(department.data, dict):
            return ""
        guidance_keys = (
            "guidance", "department_guidance", "service_scope", "policy_note",
            "resolution_guidance",
        )
        values = [
            department.data[key].strip()
            for key in guidance_keys
            if isinstance(department.data.get(key), str)
            and department.data[key].strip()
        ]
        return mask_text(" ".join(values))[:700]
