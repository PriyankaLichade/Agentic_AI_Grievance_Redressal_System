"""Complaint completeness, privacy, safety, and attachment-metadata checks."""

import logging
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core import config
from app.core.masking import mask_text
from app.core.safety import screen_text

logger = logging.getLogger(__name__)

VerificationStatus = Literal["VERIFIED", "NEEDS_INFORMATION", "HUMAN_REVIEW"]


class VerificationSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AttachmentMetadata(VerificationSchema):
    filename: str = Field(min_length=1, max_length=260)
    media_type: str = Field(min_length=1, max_length=120)
    size_bytes: int = Field(ge=0)


class VerificationRequest(VerificationSchema):
    original_text: str = Field(min_length=1, max_length=10000)
    category_id: str | None = None
    description: str | None = None
    location: dict | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    attachments: list[AttachmentMetadata] = Field(default_factory=list)


class VerificationResult(VerificationSchema):
    status: VerificationStatus
    missing_information: list[str] = Field(default_factory=list)
    safety_flags: list[str] = Field(default_factory=list)
    privacy_flags: list[str] = Field(default_factory=list)
    attachment_warnings: list[str] = Field(default_factory=list)
    evidence_status: Literal["NOT_PROVIDED", "METADATA_ONLY", "METADATA_INVALID"]
    evidence_summary: str
    confidence: float = Field(ge=0, le=1)
    human_review_required: bool
    human_review_reasons: list[str] = Field(default_factory=list)
    complaint_rejected: Literal[False] = False
    processing_status: Literal["COMPLETED", "FAILED"] = "COMPLETED"
    error_code: str | None = None


_ALLOWED_MEDIA_TYPES = frozenset({
    "image/jpeg",
    "image/png",
    "image/webp",
    "application/pdf",
    "text/plain",
})
_MAX_ATTACHMENT_BYTES = 15 * 1024 * 1024


class VerificationAgent:
    """Deterministic checks that recommend review without rejecting a complaint."""

    def verify(self, request: VerificationRequest) -> VerificationResult:
        started_at = time.perf_counter()
        missing = self._missing_information(request)
        safety_flags = screen_text(request.original_text)
        privacy_flags = (
            ["IDENTIFIER_PRESENT"]
            if mask_text(request.original_text) != request.original_text
            else []
        )
        attachment_warnings, evidence_status = self._validate_attachments(
            request.attachments
        )

        reasons = []
        if safety_flags:
            reasons.append("SAFETY_SIGNAL")
        if privacy_flags:
            reasons.append("PRIVACY_IDENTIFIER_PRESENT")
        if attachment_warnings:
            reasons.append("ATTACHMENT_REVIEW_REQUIRED")
        if missing:
            reasons.append("REQUIRED_INFORMATION_MISSING")
        if request.confidence is None or request.confidence < config.CONFIDENCE_THRESHOLD:
            reasons.append("UNDERSTANDING_CONFIDENCE_LOW")

        human_review = bool(reasons)
        if safety_flags or privacy_flags or attachment_warnings or (
            request.confidence is not None
            and request.confidence < config.CONFIDENCE_THRESHOLD
        ):
            status: VerificationStatus = "HUMAN_REVIEW"
        elif missing:
            status = "NEEDS_INFORMATION"
        else:
            status = "VERIFIED"

        field_count = 3
        complete_count = field_count - len(missing)
        baseline = max(0.0, complete_count / field_count)
        confidence = min(baseline, request.confidence) if request.confidence is not None else baseline
        if attachment_warnings or safety_flags or privacy_flags:
            confidence = min(confidence, 0.5)

        result = VerificationResult(
            status=status,
            missing_information=missing,
            safety_flags=safety_flags,
            privacy_flags=privacy_flags,
            attachment_warnings=attachment_warnings,
            evidence_status=evidence_status,
            evidence_summary=self._evidence_summary(evidence_status),
            confidence=round(confidence, 2),
            human_review_required=human_review,
            human_review_reasons=reasons,
        )
        logger.info(
            "verification_agent_completed",
            extra={
                "status": result.status,
                "review_reasons": result.human_review_reasons,
                "latency_ms": max(0, round((time.perf_counter() - started_at) * 1000)),
            },
        )
        return result

    @staticmethod
    def _missing_information(request: VerificationRequest) -> list[str]:
        missing = []
        if not request.category_id:
            missing.append("category")
        if not (request.description or "").strip():
            missing.append("description")
        location_value = (
            request.location.get("value")
            if isinstance(request.location, dict)
            else None
        )
        if not isinstance(location_value, str) or not location_value.strip():
            missing.append("location")
        return missing

    @staticmethod
    def _validate_attachments(
        attachments: list[AttachmentMetadata],
    ) -> tuple[list[str], Literal["NOT_PROVIDED", "METADATA_ONLY", "METADATA_INVALID"]]:
        if not attachments:
            return [], "NOT_PROVIDED"
        warnings = []
        for attachment in attachments:
            if attachment.media_type.casefold() not in _ALLOWED_MEDIA_TYPES:
                warnings.append("UNSUPPORTED_MEDIA_TYPE")
            if attachment.size_bytes == 0 or attachment.size_bytes > _MAX_ATTACHMENT_BYTES:
                warnings.append("ATTACHMENT_SIZE_OUT_OF_RANGE")
        if warnings:
            return list(dict.fromkeys(warnings)), "METADATA_INVALID"
        return ["CONTENT_NOT_INSPECTED"], "METADATA_ONLY"

    @staticmethod
    def _evidence_summary(
        evidence_status: Literal["NOT_PROVIDED", "METADATA_ONLY", "METADATA_INVALID"],
    ) -> str:
        return {
            "NOT_PROVIDED": "No attachment was supplied; the complaint text was checked.",
            "METADATA_ONLY": "Attachment metadata is valid, but file content has not been inspected.",
            "METADATA_INVALID": "Attachment metadata needs officer review; the complaint remains recorded.",
        }[evidence_status]
