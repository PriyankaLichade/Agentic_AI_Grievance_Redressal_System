import asyncio
import hashlib
import hmac
import json
import math
import secrets
import time
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.api.auth import router as citizen_auth_router
from app.api.complaints import router as citizen_complaints_router
from app.core import config
from app.core.attachments import attachment_path
from app.core.intake_catalog import (
    category_requirements,
    intake_field_definitions,
    validate_intake_answers,
)
from app.core.ocr import extract_attachment_text
from app.core.stt import GroqWhisperTranscriber, SpeechServiceUnavailable
from app.agents.action import (
    ActionAgent,
    ActionRequest,
    MockOutboundAdapter,
    dispatch_event,
    enqueue_event,
    retry_event,
)
from app.agents.grouping import GroupingAgent, GroupingRequest
from app.agents.duplicates import (
    group_case_with_candidate,
    ungroup_case,
)
from app.agents.intake import (
    IntakeAgent,
    UnderstandingRequest,
    _field_question,
    _verified_location,
)
from app.agents.predictive import PredictiveAgent, PredictiveRequest
from app.agents.retrieval import RetrievalAgent, RetrievalRequest
from app.agents.verification import VerificationAgent, VerificationRequest
from app.workflows.grievance import GrievanceWorkflow, StageOutput
from app.agents.policy import evaluate_policy, requires_sensitive_review
from app.core.audit import write_action_audit, write_ai_audit
from app.core.citizen_auth import citizen_for_token
from app.core.grievance_service import close_grievance
from app.core.llm import LLMClient
from app.core.masking import mask_text
from app.core.memory import (
    EmbeddingProvider,
    get_local_e5_embedder,
    search_case_memory,
)
from app.core.officer_auth import (
    authenticate_user,
    create_login_session,
    revoke_login_session,
    seed_demo_users,
    user_for_token,
)
from app.core.safety import has_immediate_danger
from app.core.status_transitions import (
    InvalidStatusTransition,
    transition_grievance,
)
from app.core.tracing import (
    configured_model_labels,
    emit_grievance_trace,
)
from app.core.sla import (
    calculate_sla_metrics,
    effective_now,
    load_sla_reference_data,
    recurrence_signal_is_active,
    run_sla_monitor,
)
from app.db.models import (
    AuditLog,
    ActionApproval,
    Base,
    CaseAssignment,
    Category,
    CitizenComplaintOwnership,
    CitizenDraftOwnership,
    ComplaintAttachment,
    Department,
    DuplicateAssessment,
    Grievance,
    IntakeDraft,
    IntakeDraftDetails,
    IntakeTraceState,
    OfficerUser,
    OutboxEvent,
    RecurrenceSignal,
    ResolutionProposal,
    SlaAlert,
    SlaTestClock,
    TicketAccess,
    install_audit_append_only,
)
from app.db.session import SessionLocal, engine
from app.db.reindex_memory import ensure_history_index_current


@asynccontextmanager
async def lifespan(application: FastAPI):
    database_engine = getattr(application.state, "database_engine", engine)
    install_audit_append_only(database_engine)
    Base.metadata.create_all(database_engine)
    with Session(database_engine) as session:
        seed_demo_users(session)
    monitor_task = None
    if database_engine is engine:
        monitor_task = asyncio.create_task(_sla_monitor_loop(database_engine))
    try:
        yield
    finally:
        if monitor_task is not None:
            monitor_task.cancel()
            with suppress(asyncio.CancelledError):
                await monitor_task
        active_agent = getattr(application.state, "intake_agent", _intake_agent)
        if isinstance(active_agent.llm, LLMClient):
            active_agent.llm.close()


app = FastAPI(title="AI_Redressable_Intelligence_System", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Authorization", "Content-Type"],
)
app.include_router(citizen_auth_router)
app.include_router(citizen_complaints_router)


def _memory_embedder() -> tuple[EmbeddingProvider | None, str | None]:
    existing = getattr(app.state, "memory_embedder", None)
    if existing is not None:
        return existing, None
    try:
        embedder = get_local_e5_embedder(config.MEMORY_EMBEDDING_MODEL)
    except Exception as error:
        reason = type(error).__name__
        app.state.memory_embedding_error = reason
        return None, reason
    app.state.memory_embedder = embedder
    app.state.memory_embedding_error = None
    return embedder, None


async def _sla_monitor_loop(database_engine):
    while True:
        await asyncio.to_thread(_monitor_with_engine, database_engine)
        await asyncio.sleep(config.SLA_MONITOR_INTERVAL_SECONDS)


def _monitor_with_engine(database_engine) -> dict[str, int]:
    with Session(database_engine) as session:
        return run_sla_monitor(session)


class PolicyEvaluationRequest(BaseModel):
    category_id: str | None = None
    confidence: Any = None
    complaint_text: str
    safety_flags: list[str] = Field(default_factory=list)


class DraftStartRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    language: str | None = Field(default=None, max_length=40)

    @field_validator("text")
    @classmethod
    def require_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must contain non-whitespace characters.")
        return value


class DraftTextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)

    @field_validator("text")
    @classmethod
    def require_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must contain non-whitespace characters.")
        return value


class OfficerLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)


class ReassignRequest(BaseModel):
    department_id: str = Field(min_length=1, max_length=120)
    assignee: str = Field(min_length=1, max_length=160)

    @field_validator("department_id", "assignee")
    @classmethod
    def require_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Value must contain non-whitespace characters.")
        return value.strip()


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["APPROVE", "REJECT"]
    department_id: str | None = Field(default=None, max_length=120)
    assignee: str | None = Field(default=None, max_length=160)
    reason: str = Field(default="", max_length=1000)

    @field_validator("department_id", "assignee", "reason")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None


class CategoryChangeRequest(BaseModel):
    category_id: str = Field(min_length=1, max_length=120)


class ResolutionRequest(BaseModel):
    proposal_text: str = Field(min_length=1, max_length=10000)

    @field_validator("proposal_text")
    @classmethod
    def require_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Resolution must contain non-whitespace characters.")
        return value.strip()


class DuplicateGroupRequest(BaseModel):
    candidate_reference: str = Field(min_length=1, max_length=120)


class SlaTestClockRequest(BaseModel):
    enabled: bool
    frozen_at: datetime | None = None


def _database_engine():
    return getattr(app.state, "database_engine", engine)


def get_db():
    factory = SessionLocal if _database_engine() is engine else sessionmaker(_database_engine())
    with factory() as session:
        yield session


def current_officer(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> OfficerUser:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Officer authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization.removeprefix("Bearer ").strip()
    user = user_for_token(db, token) if token else None
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Officer session is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_roles(*roles: str):
    def check_role(user: OfficerUser = Depends(current_officer)) -> OfficerUser:
        if user.role not in roles:
            raise HTTPException(status_code=403, detail="This action is not permitted.")
        return user
    return check_role


def _agent() -> IntakeAgent:
    return getattr(app.state, "intake_agent", _intake_agent)


_intake_agent = IntakeAgent()
_verification_agent = VerificationAgent()
_retrieval_agent = RetrievalAgent()
_grouping_agent = GroupingAgent()
_predictive_agent = PredictiveAgent()
_action_agent = ActionAgent()
_default_action_adapter = MockOutboundAdapter()


def _category_candidates(db: Session) -> list[dict[str, str]]:
    rows = db.scalars(select(Category).order_by(Category.category_id)).all()
    required_by_category = category_requirements()
    fields = intake_field_definitions()
    return [
        {
            "category_id": row.category_id,
            "category": row.category,
            "subcategory": row.subcategory,
            "required_fields": "|".join(
                required_by_category.get(row.category_id, [])
            ),
            "field_definitions": json.dumps(
                [
                    fields[field_id]
                    for field_id in required_by_category.get(row.category_id, [])
                    if field_id in fields
                ],
                ensure_ascii=False,
            ),
        }
        for row in rows
    ]


def _validate_draft_before_confirmation(
    db: Session,
    draft: IntakeDraft,
) -> IntakeDraftDetails:
    details = _ensure_draft_details(db, draft.id)
    question_field = details.structured_data.get("question_field")
    if (
        draft.question
        and question_field
        and details.field_attempts.get(question_field, 0) < 2
    ):
        raise HTTPException(
            status_code=409,
            detail="Please answer the current follow-up or try it once more before confirming.",
        )
    active_category_ids = set(
        db.scalars(select(Category.category_id)).all()
    )
    if draft.category_id and draft.category_id not in active_category_ids:
        draft.category_id = None
        draft.confidence = None
        draft.missing_details = list(dict.fromkeys([
            *draft.missing_details,
            "category_review",
        ]))
        details.structured_data["category_ids"] = []
        details.structured_data["status"] = "collecting"
    if draft.location:
        source_text = "\n".join(
            [draft.current_text, *[
                message.get("content", "")
                for message in draft.conversation
                if message.get("role") == "user"
            ]]
        )
        revalidated_location = _verified_location(
            draft.location.get("value"),
            source_text,
        )
        location_match = revalidated_location.get("match") or {}
        revalidated_location.update({
            "locality": (
                location_match.get("village_local")
                or location_match.get("village")
                or location_match.get("ward")
            ),
            "taluka": location_match.get("taluka"),
            "pincode": None,
            "pincode_status": "unavailable",
            "landmark": draft.location.get("landmark"),
        })
        draft.location = revalidated_location
        answers, missing = validate_intake_answers(
            draft.category_id,
            details.structured_data.get("field_answers", {}),
            details.structured_data.get("field_evidence", {}),
            source_text,
        )
        details.structured_data["field_answers"] = answers
        requirements = category_requirements().get(draft.category_id, [])
        draft.missing_details = list(dict.fromkeys([
            *[item for item in draft.missing_details if item not in requirements],
            *missing,
        ]))
        details.structured_data["field_evidence"] = {
            field_id: details.structured_data.get("field_evidence", {})[field_id]
            for field_id in answers
            if field_id in details.structured_data.get("field_evidence", {})
        }
        incident_datetime = details.structured_data.get("incident_datetime", {})
        date_value = incident_datetime.get("date")
        if date_value:
            try:
                datetime.strptime(date_value, "%Y-%m-%d")
            except (TypeError, ValueError):
                incident_datetime["date"] = None
                draft.missing_details = list(dict.fromkeys([
                    *draft.missing_details,
                    "incident_date",
                ]))
        time_value = incident_datetime.get("time")
        if time_value:
            try:
                datetime.fromisoformat(f"2000-01-01T{time_value}")
            except (TypeError, ValueError):
                incident_datetime["time"] = None
                draft.missing_details = list(dict.fromkeys([
                    *draft.missing_details,
                    "incident_time",
                ]))
        details.structured_data["incident_datetime"] = incident_datetime
    valid_category_ids = set(
        db.scalars(select(Category.category_id)).all()
    )
    details.structured_data["category_ids"] = [
        category_id
        for category_id in details.structured_data.get("category_ids", [])
        if category_id in valid_category_ids
    ]
    return details


def _draft_by_token(
    db: Session,
    draft_id: str,
    authorization: str | None,
) -> tuple[IntakeDraft, str]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=404, detail="Draft not found.")
    token = authorization.removeprefix("Bearer ").strip()
    draft = db.scalar(
        select(IntakeDraft).where(IntakeDraft.id == draft_id).with_for_update()
    )
    if (
        draft is None
        or not token
        or not hmac.compare_digest(
            draft.access_token_hash,
            hashlib.sha256(token.encode("utf-8")).hexdigest(),
        )
    ):
        raise HTTPException(status_code=404, detail="Draft not found.")
    return draft, token


def _citizen_owner_from_optional_authorization(
    db: Session,
    authorization: str | None,
) -> int | None:
    if authorization is None:
        return None
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Citizen session is invalid.")
    token = authorization.removeprefix("Bearer ").strip()
    user = citizen_for_token(db, token) if token else None
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Citizen session is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user.id


def _ticket_token(draft_token: str, draft_id: str) -> str:
    return hmac.new(
        draft_token.encode("utf-8"),
        f"district-grievance-ticket:{draft_id}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _authorized_ticket(
    db: Session,
    reference_no: str,
    authorization: str | None,
) -> tuple[Grievance, TicketAccess]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=404, detail="Ticket not found.")
    token = authorization.removeprefix("Bearer ").strip()
    grievance = db.scalar(
        select(Grievance).where(Grievance.reference_no == reference_no)
    )
    access = db.get(TicketAccess, grievance.id) if grievance else None
    if (
        grievance is None
        or access is None
        or not token
        or not hmac.compare_digest(
            access.access_token_hash,
            hashlib.sha256(token.encode("utf-8")).hexdigest(),
        )
    ):
        raise HTTPException(status_code=404, detail="Ticket not found.")
    return grievance, access


def _case_by_reference(db: Session, reference_no: str) -> Grievance:
    grievance = db.scalar(
        select(Grievance).where(Grievance.reference_no == reference_no)
    )
    if grievance is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    return grievance


def _decision_strength(decision: str) -> int:
    return {"AUTO_PATH": 0, "ROUTE_TO_OFFICER": 1, "HUMAN_REVIEW": 2}.get(
        decision, 2
    )


def _stricter_decision(current: str, candidate: str) -> str:
    return (
        candidate
        if _decision_strength(candidate) > _decision_strength(current)
        else current
    )


def _safe_time(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _apply_intake_result(draft: IntakeDraft, result: dict) -> None:
    draft.language = result["language"]
    draft.english_text = result["english_text"]
    draft.category_id = result["category_id"]
    draft.description = result["description"]
    draft.location = result["location"]
    draft.urgency = result["urgency"]
    draft.missing_details = result["missing_details"]
    draft.candidate_issues = result["candidate_issues"]
    draft.selected_issue_index = result["selected_issue_index"]
    draft.confidence = None if draft.llm_failed or result["llm_failed"] else result["confidence"]
    draft.llm_failed = draft.llm_failed or result["llm_failed"]
    draft.safety_flags = list(dict.fromkeys([*draft.safety_flags, *result["safety_flags"]]))
    draft.questions_asked = result["questions_asked"]
    draft.question = result["question"]
    if draft.question:
        draft.conversation.append({"role": "assistant", "content": draft.question})


def _trace_language_code(value: str | None) -> str:
    language = (value or "").casefold()
    if language.startswith(("mr", "mar")):
        return "marathi"
    if language.startswith(("hi", "hin")):
        return "hindi"
    if "roman" in language:
        return "romanised"
    if language.startswith("en") or not language:
        return "english"
    return "unknown"


def _ensure_draft_details(db: Session, draft_id: str) -> IntakeDraftDetails:
    details = db.get(IntakeDraftDetails, draft_id)
    if details is None:
        details = IntakeDraftDetails(draft_id=draft_id)
        db.add(details)
        db.flush()
    return details


def _run_intake(db: Session, draft: IntakeDraft) -> None:
    started_at = time.perf_counter()
    details = _ensure_draft_details(db, draft.id)
    result = _agent().process_structured(UnderstandingRequest(
        raw_text=draft.current_text,
        categories=_category_candidates(db),
        conversation=draft.conversation,
        preferred_language=draft.preferred_language or None,
        questions_asked=draft.questions_asked,
        field_attempts=details.field_attempts,
    )).model_dump(mode="json")
    selected_index = result["selected_issue_index"]
    selected_issue = (
        result["candidate_issues"][selected_index]
        if selected_index is not None
        and 0 <= selected_index < len(result["candidate_issues"])
        else {}
    )
    category_id = result["category_id"]
    if selected_issue and category_id:
        prior_details = details.structured_data
        if not isinstance(prior_details, dict):
            prior_details = {}
        prior_category_id = prior_details.get("field_category_id") or draft.category_id
        prior_answers = prior_details.get("field_answers", {})
        prior_evidence = prior_details.get("field_evidence", {})
        if prior_category_id != category_id:
            prior_answers = {}
            prior_evidence = {}
        if not isinstance(prior_answers, dict):
            prior_answers = {}
        if not isinstance(prior_evidence, dict):
            prior_evidence = {}
        current_answers = selected_issue.get("field_answers", {})
        current_evidence = selected_issue.get("field_evidence", {})
        if not isinstance(current_answers, dict):
            current_answers = {}
        if not isinstance(current_evidence, dict):
            current_evidence = {}
        source_text = "\n".join([
            draft.current_text,
            *[
                message.get("content", "")
                for message in draft.conversation
                if message.get("role") == "user"
            ],
        ])
        merged_answers, missing_fields = validate_intake_answers(
            category_id,
            {**prior_answers, **current_answers},
            {**prior_evidence, **current_evidence},
            source_text,
        )
        required_fields = category_requirements().get(category_id, [])
        other_missing = [
            item for item in result["missing_details"]
            if item not in required_fields
        ]
        result["missing_details"] = list(dict.fromkeys([
            *other_missing,
            *missing_fields,
        ]))
        selected_issue["field_answers"] = merged_answers
        selected_issue["field_evidence"] = {
            field_id: ({**prior_evidence, **current_evidence})[field_id]
            for field_id in merged_answers
        }
        selected_issue["missing_details"] = result["missing_details"]
        result["candidate_issues"][selected_index] = selected_issue

        old_question_field = result["question_field"]
        old_question = result["question"]
        questions_asked = list(result["questions_asked"])
        if old_question_field and old_question and questions_asked:
            if questions_asked[-1] == old_question:
                questions_asked.pop()
        next_question_field = next(
            (
                field_id for field_id in required_fields
                if field_id in missing_fields
                and details.field_attempts.get(field_id, 0) < 2
            ),
            None,
        )
        result["question_field"] = next_question_field
        if next_question_field:
            result["question"] = _field_question(
                next_question_field,
                draft.preferred_language or result["language"],
            )
            questions_asked.append(result["question"])
        elif old_question_field:
            result["question"] = None
        result["questions_asked"] = questions_asked
        result["status"] = (
            "ready_for_confirmation"
            if not result["question"] and not result["missing_details"]
            else "collecting"
        )

    verification = _verification_agent.verify(VerificationRequest(
        original_text=draft.current_text,
        category_id=result["category_id"],
        description=result["description"],
        location=result["location"],
        confidence=result["confidence"],
    ))
    result["safety_flags"] = list(dict.fromkeys([
        *result["safety_flags"],
        *verification.safety_flags,
        *verification.privacy_flags,
    ]))
    if has_immediate_danger(result["safety_flags"]):
        result["urgency"] = "critical"
        result["urgency_reason"] = (
            "Immediate danger requires urgent human attention. Call 112 if anyone is in danger."
        )
    if result["confidence"] is not None:
        result["confidence"] = min(result["confidence"], verification.confidence)
    result["verification"] = verification.model_dump(mode="json")
    _apply_intake_result(draft, result)
    details.structured_data = {
        "category_ids": result["category_ids"],
        "category_name": result["category"],
        "field_category_id": result["category_id"],
        "language_code": result["language_code"],
        "location": result["location"],
        "incident_datetime": result["incident_datetime"],
        "urgency_reason": result["urgency_reason"],
        "question_field": result["question_field"],
        "field_answers": selected_issue.get("field_answers", {}),
        "field_evidence": selected_issue.get("field_evidence", {}),
        "missing_details": result["missing_details"],
        "status": result["status"],
    }
    elapsed_ms = max(0, round((time.perf_counter() - started_at) * 1000))
    trace_state = db.get(IntakeTraceState, draft.id)
    metadata = dict(trace_state.safe_metadata) if trace_state else {}
    metadata.update({
        "status": "LLM_FAILED" if draft.llm_failed else "COMPLETED",
        "language": _trace_language_code(draft.language),
        "category_code": draft.category_id,
        "safety_codes": list(draft.safety_flags),
        "models": configured_model_labels(),
        "latency_ms": min(
            86_400_000,
            int(metadata.get("latency_ms", 0)) + elapsed_ms,
        ),
        "attempts": min(100, int(metadata.get("attempts", 0)) + 1),
        "error_code": "LLM_UNAVAILABLE" if draft.llm_failed else None,
        "verification_status": verification.status,
        "verification_review_required": verification.human_review_required,
        "verification_reason_codes": verification.human_review_reasons,
        "verification_confidence": verification.confidence,
        "verification_evidence_status": verification.evidence_status,
        "verification_privacy_codes": verification.privacy_flags,
        "verification_attachment_codes": verification.attachment_warnings,
    })
    if trace_state is None:
        trace_state = IntakeTraceState(draft_id=draft.id, safe_metadata=metadata)
    else:
        trace_state.safe_metadata = metadata
    db.add(trace_state)
    write_ai_audit(
        db,
        "INTAKE_DRAFT_PROCESSED",
        result["confidence"],
        f"status={metadata['status']}; language={metadata['language']}; "
        f"category={metadata.get('category_code') or 'unresolved'}; "
        f"missing_fields={len(result['missing_details'])}; "
        f"configured_models={','.join(configured_model_labels())}",
        model="langgraph-intake",
    )


def _policy_trace_reason_code(result: dict) -> str:
    rules = set(result.get("matched_rules", ()))
    if "VERIFICATION_REVIEW" in rules:
        return "VERIFICATION_REVIEW"
    if "IMMEDIATE_DANGER" in rules:
        return "IMMEDIATE_DANGER"
    if "SENSITIVE_MATTER" in rules or "CATEGORY_SENSITIVE" in rules:
        return "SENSITIVE_MATTER"
    if "SAFETY_SIGNAL" in rules:
        return "SAFETY_SIGNAL"
    if "CATEGORY_UNKNOWN" in rules or any(
        rule.startswith("CONFIDENCE_") for rule in rules
    ):
        return "POLICY_GATE"
    if "AUTO_RESOLUTION_DISABLED" in rules:
        return "OFFICER_ROUTE"
    return "AUTO_PATH"


def _draft_payload(
    draft: IntakeDraft,
    details: IntakeDraftDetails | None = None,
) -> dict:
    return {
        "draft_id": draft.id,
        "status": draft.status,
        "original_text": draft.original_text,
        "current_text": draft.current_text,
        "language": draft.language,
        "english_text": draft.english_text,
        "category_id": draft.category_id,
        "description": draft.description,
        "location": draft.location,
        "urgency": draft.urgency,
        "missing_details": draft.missing_details,
        "candidate_issues": draft.candidate_issues,
        "selected_issue_index": draft.selected_issue_index,
        "confidence": draft.confidence,
        "safety_flags": draft.safety_flags,
        "emergency_number": 112 if has_immediate_danger(draft.safety_flags) else None,
        "llm_failed": draft.llm_failed,
        "question": draft.question,
        "questions_asked": draft.questions_asked,
        "structured_data": details.structured_data if details else {},
        "field_attempts": details.field_attempts if details else {},
    }


def _reference_number(db: Session) -> str:
    for _ in range(5):
        suffix = secrets.token_hex(4).upper()
        reference = f"GRV-{datetime.now(timezone.utc):%Y%m%d}-{suffix}"
        exists = db.scalar(
            select(Grievance.id).where(Grievance.reference_no == reference)
        )
        if exists is None:
            return reference
    raise RuntimeError("Could not generate a unique grievance reference.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/categories")
def categories(db: Session = Depends(get_db)):
    rows = db.scalars(select(Category).order_by(Category.category_id))
    return [{k: v for k, v in vars(r).items() if not k.startswith("_")} for r in rows]


@app.get("/departments")
def departments(db: Session = Depends(get_db)):
    rows = db.scalars(select(Department).order_by(Department.department_id))
    return [{"department_id": r.department_id, "department_name": r.department_name}
            for r in rows]


@app.post("/policy/evaluate")
def evaluate_policy_dry_run(
    request: PolicyEvaluationRequest,
    db: Session = Depends(get_db),
):
    category = db.get(Category, request.category_id) if request.category_id else None
    result = evaluate_policy(
        category_id=request.category_id,
        confidence=request.confidence,
        complaint_text=request.complaint_text,
        safety_flags=request.safety_flags,
        category=category,
    )
    confidence = request.confidence
    if not (
        isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and 0 <= confidence <= 1
        and math.isfinite(confidence)
    ):
        confidence = None
    write_ai_audit(
        db,
        "POLICY_EVALUATED",
        confidence,
        result["reason"],
        complaint_text=request.complaint_text,
    )
    db.commit()
    return result


@app.post("/intake/drafts")
def start_intake_draft(
    request: DraftStartRequest,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    access_token = secrets.token_urlsafe(32)
    preferred_language = request.language or ""
    if preferred_language.strip().casefold() in {"auto", "auto detect", "detect"}:
        preferred_language = ""
    draft = IntakeDraft(
        id=secrets.token_urlsafe(18),
        access_token_hash=hashlib.sha256(access_token.encode("utf-8")).hexdigest(),
        original_text=request.text,
        current_text=request.text,
        preferred_language=preferred_language,
        conversation=[],
        questions_asked=[],
        safety_flags=[],
    )
    db.add(draft)
    db.flush()
    details = IntakeDraftDetails(draft_id=draft.id)
    db.add(details)
    db.flush()
    owner_user_id = _citizen_owner_from_optional_authorization(db, authorization)
    if owner_user_id is not None:
        db.add(CitizenDraftOwnership(draft_id=draft.id, user_id=owner_user_id))
    _run_intake(db, draft)
    db.commit()
    return {
        "access_token": access_token,
        "draft": _draft_payload(draft, details),
    }


@app.post("/api/intake/voice")
async def transcribe_intake_voice(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    allowed_types = {
        "audio/aac",
        "audio/flac",
        "audio/mp4",
        "audio/mpeg",
        "audio/ogg",
        "audio/wav",
        "audio/webm",
        "audio/x-m4a",
        "audio/x-wav",
    }
    media_type = (file.content_type or "").split(";", 1)[0].casefold()
    if media_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="Use a supported audio recording format.",
        )
    if language not in {None, "en", "hi", "mr"}:
        raise HTTPException(
            status_code=422,
            detail="Language hint must be en, hi, or mr.",
        )
    audio = await file.read(15 * 1024 * 1024 + 1)
    if len(audio) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio must be 15 MB or smaller.")
    if not audio:
        raise HTTPException(status_code=422, detail="The audio recording is empty.")
    transcriber = getattr(
        app.state, "speech_transcriber", GroqWhisperTranscriber()
    )
    started_at = time.perf_counter()
    try:
        result = await transcriber.transcribe(
            audio,
            filename=file.filename or "complaint-audio.webm",
            content_type=media_type,
            language=language,
        )
    except SpeechServiceUnavailable as error:
        write_ai_audit(
            db,
            "VOICE_TRANSCRIPTION_FAILED",
            None,
            "Speech transcription provider was unavailable.",
            model="groq-whisper",
        )
        db.commit()
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    latency_ms = max(0, round((time.perf_counter() - started_at) * 1000))
    write_ai_audit(
        db,
        "VOICE_TRANSCRIBED",
        result.confidence,
        f"Speech transcription completed; language {result.language or 'unknown'}; "
        "provider confidence unavailable.",
        model="groq-whisper",
    )
    db.commit()
    emit_grievance_trace(
        [("Intake", {
            "status": "COMPLETED",
            "language": _trace_language_code(result.language),
            "models": ["groq-whisper-large-v3-turbo"],
            "latency_ms": latency_ms,
        })],
        sensitive=False,
    )
    return {
        "transcript": result.text,
        "language": result.language,
        "confidence": result.confidence,
    }


@app.post("/intake/drafts/{draft_id}/reply")
def reply_to_intake_draft(
    draft_id: str,
    request: DraftTextRequest,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, _ = _draft_by_token(db, draft_id, authorization)
    if draft.status != "DRAFT":
        raise HTTPException(status_code=409, detail="Draft is no longer open.")
    details = _ensure_draft_details(db, draft.id)
    question_field = details.structured_data.get("question_field")
    if question_field:
        attempts = dict(details.field_attempts)
        attempts[question_field] = min(2, attempts.get(question_field, 0) + 1)
        details.field_attempts = attempts
    draft.conversation.append({"role": "user", "content": request.text})
    draft.question = None
    _run_intake(db, draft)
    db.commit()
    return {"draft": _draft_payload(draft, details)}


@app.get("/intake/drafts/{draft_id}")
def get_intake_draft(
    draft_id: str,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, _ = _draft_by_token(db, draft_id, authorization)
    return {
        "draft": _draft_payload(draft, db.get(IntakeDraftDetails, draft.id))
    }


@app.put("/intake/drafts/{draft_id}")
def edit_intake_draft(
    draft_id: str,
    request: DraftTextRequest,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, _ = _draft_by_token(db, draft_id, authorization)
    if draft.status != "DRAFT":
        raise HTTPException(status_code=409, detail="Draft is no longer open.")
    draft.current_text = request.text
    draft.conversation = []
    draft.question = None
    details = _ensure_draft_details(db, draft.id)
    details.field_attempts = {}
    details.structured_data = {}
    _run_intake(db, draft)
    db.commit()
    return {"draft": _draft_payload(draft, details)}


@app.post("/intake/drafts/{draft_id}/confirm")
def confirm_intake_draft(
    draft_id: str,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, draft_token = _draft_by_token(db, draft_id, authorization)
    if draft.status == "CONFIRMED" and draft.ticket_id is not None:
        grievance = db.get(Grievance, draft.ticket_id)
        if grievance is None:
            raise HTTPException(status_code=404, detail="Ticket not found.")
        return {
            "reference_no": grievance.reference_no,
            "ticket_access_token": _ticket_token(draft_token, draft.id),
            "status": grievance.status,
            "decision": db.get(TicketAccess, grievance.id).policy_decision,
            "already_confirmed": True,
        }
    if draft.status != "DRAFT":
        raise HTTPException(status_code=409, detail="Draft cannot be confirmed.")

    details = _validate_draft_before_confirmation(db, draft)
    intake_trace_state = db.get(IntakeTraceState, draft.id)
    verification_metadata = (
        intake_trace_state.safe_metadata if intake_trace_state else {}
    )
    verification_review_required = bool(
        verification_metadata.get("verification_review_required")
    )

    category = db.get(Category, draft.category_id) if draft.category_id else None
    preflight_sensitive = requires_sensitive_review(
        draft.category_id,
        draft.current_text,
        draft.safety_flags,
        category,
    )
    reference_no = _reference_number(db)
    grievance = Grievance(
        reference_no=reference_no,
        original_text=draft.current_text,
        language=draft.language,
        category_id=draft.category_id,
        location=draft.location or {"value": None, "verified": False,
                                    "status": "unverified"},
        status="SUBMITTED",
        sensitive=preflight_sensitive,
        identity_hiding=(
            preflight_sensitive
            or bool(category and category.identity_hiding)
        ),
    )
    db.add(grievance)
    db.flush()
    draft_ownership = db.get(CitizenDraftOwnership, draft.id)
    if draft_ownership is not None:
        db.add(CitizenComplaintOwnership(
            grievance_id=grievance.id,
            user_id=draft_ownership.user_id,
        ))

    embedder, embedding_error = (
        _memory_embedder() if not grievance.sensitive else (None, None)
    )
    selected_issue = (
        draft.candidate_issues[draft.selected_issue_index]
        if draft.selected_issue_index is not None
        and 0 <= draft.selected_issue_index < len(draft.candidate_issues)
        else {}
    )
    ticket_token = _ticket_token(draft_token, draft.id)
    policy_latency_ms = 0

    def run_understanding(_context: dict) -> StageOutput:
        metadata = dict(intake_trace_state.safe_metadata) if intake_trace_state else {}
        failed = bool(draft.llm_failed)
        return StageOutput(
            "NEEDS_REVIEW" if failed else "COMPLETED",
            metadata,
            requires_human_review=failed,
        )

    def run_verification(_context: dict) -> StageOutput:
        metadata = dict(intake_trace_state.safe_metadata) if intake_trace_state else {}
        status = metadata.get("verification_status", "VERIFIED")
        return StageOutput(
            status,
            metadata,
            requires_human_review=verification_review_required,
        )

    def run_retrieval(_context: dict) -> StageOutput:
        retrieval_result = _retrieval_agent.retrieve(
            db,
            RetrievalRequest(
                complaint_text=draft.english_text or draft.current_text,
                category_id=draft.category_id,
                sensitive=grievance.sensitive,
            ),
            embedder=embedder,
            embedding_error=embedding_error,
        )
        for citation in retrieval_result.evidence:
            write_ai_audit(
                db, "RETRIEVAL_SOURCE", citation.score,
                f"{citation.citation_id}: {citation.excerpt}",
                model="retrieval", reference_no=reference_no,
            )
        for recommendation in retrieval_result.recommendations:
            write_ai_audit(
                db, "RETRIEVAL_RECOMMENDATION", None,
                f"{recommendation.code}: {recommendation.text} Sources: "
                f"{', '.join(recommendation.citations)}",
                model="retrieval", reference_no=reference_no,
            )
        return StageOutput(retrieval_result.status, retrieval_result)

    def run_grouping(_context: dict) -> StageOutput:
        grouping_started_at = time.perf_counter()
        grouping_result = _grouping_agent.process(
            db,
            GroupingRequest.from_grievance(grievance),
            embedder=embedder,
            embedding_error=embedding_error,
        )
        duplicate_result = db.get(DuplicateAssessment, grievance.id)
        if duplicate_result is None:
            raise RuntimeError("Grouping agent did not persist its assessment.")
        write_ai_audit(
            db, "GROUPING_ASSESSED", grouping_result.score,
            f"{grouping_result.status}; incident {grouping_result.incident_id}; "
            f"candidate {grouping_result.matched_reference or 'none'}; "
            f"mode {grouping_result.matching_mode}; {grouping_result.reason}",
            model="grouping", reference_no=reference_no,
        )
        workflow_values["grouping_latency_ms"] = max(
            0, round((time.perf_counter() - grouping_started_at) * 1000)
        )
        return StageOutput(grouping_result.status, grouping_result)

    def run_policy(_context: dict) -> StageOutput:
        nonlocal policy_latency_ms
        policy_started_at = time.perf_counter()
        policy_result = evaluate_policy(
            category_id=draft.category_id,
            confidence=None if draft.llm_failed else draft.confidence,
            complaint_text=draft.current_text,
            safety_flags=draft.safety_flags,
            category=category,
        )
        if draft.llm_failed:
            policy_result["decision"] = "HUMAN_REVIEW"
            policy_result["reason"] = "Intake processing failed; human review is required."
        elif verification_review_required:
            policy_result["decision"] = "HUMAN_REVIEW"
            policy_result["reason"] = "Verification checks require human review."
            policy_result["matched_rules"] = list(dict.fromkeys([
                *policy_result["matched_rules"], "VERIFICATION_REVIEW",
            ]))
        grievance.sensitive = grievance.sensitive or policy_result["sensitive"]
        grievance.identity_hiding = (
            grievance.identity_hiding or policy_result["identity_hiding"]
        )
        policy_latency_ms = max(
            0, round((time.perf_counter() - policy_started_at) * 1000)
        )
        workflow_values["Policy"] = policy_result
        return StageOutput(
            "COMPLETED", policy_result,
            requires_human_review=policy_result["decision"] == "HUMAN_REVIEW",
        )

    def run_action(_context: dict) -> StageOutput:
        policy_result = workflow_values["Policy"]
        db.add(TicketAccess(
            ticket_id=grievance.id,
            access_token_hash=hashlib.sha256(ticket_token.encode("utf-8")).hexdigest(),
            english_text=draft.english_text,
            description=draft.description,
            urgency=draft.urgency,
            location_verified=bool(draft.location and draft.location.get("verified")),
            policy_decision=policy_result["decision"],
            confidence=draft.confidence,
            llm_failed=draft.llm_failed,
            safety_flags=draft.safety_flags,
        ))
        draft.status = "CONFIRMED"
        draft.ticket_id = grievance.id
        action_started_at = time.perf_counter()
        action_result = _action_agent.execute(
            db,
            grievance,
            category,
            ActionRequest(
                grievance_id=grievance.id,
                reference_no=grievance.reference_no,
                category_id=grievance.category_id,
                department_id=policy_result.get("department_id"),
                assignee=policy_result.get("assignee"),
                sla_days=policy_result.get("sla_days"),
                decision=policy_result["decision"],
                sensitive=grievance.sensitive,
                urgent_alert=policy_result.get("urgent_alert", False),
                sentiment=selected_issue.get("sentiment", "unknown"),
                policy_reason=policy_result.get("reason", ""),
            ),
            adapter=getattr(app.state, "action_adapter", _default_action_adapter),
        )
        workflow_values["action_latency_ms"] = max(
            0, round((time.perf_counter() - action_started_at) * 1000)
        )
        if action_result.approval_required:
            approval = db.get(ActionApproval, grievance.id)
            if approval is None:
                db.add(ActionApproval(
                    grievance_id=grievance.id,
                    status="PENDING",
                    reason=action_result.explanation,
                ))
            write_ai_audit(
                db, "ACTION_APPROVAL_REQUIRED", None, action_result.explanation,
                model="action-agent", reference_no=reference_no,
            )
        status = {
            "EXECUTED": "COMPLETED",
            "PARTIAL_FAILURE": "FAILED",
            "PENDING_HUMAN_APPROVAL": "PENDING_APPROVAL",
            "SKIPPED": "SKIPPED",
        }[action_result.state]
        return StageOutput(
            status, action_result,
            requires_human_review=action_result.approval_required,
        )

    def run_prediction(_context: dict) -> StageOutput:
        prediction_result = _predictive_agent.predict(
            db,
            PredictiveRequest(
                grievance_id=grievance.id,
                reference_no=grievance.reference_no,
                as_of=effective_now(db),
            ),
        )
        write_ai_audit(
            db, "SLA_RISK_PREDICTED", None,
            f"{prediction_result.risk_state}; {prediction_result.baseline_source}; "
            f"expected {prediction_result.expected_days} days; "
            f"historical sample {prediction_result.historical_sample_size}; "
            f"{prediction_result.explanation}",
            model="sla-baseline", reference_no=reference_no,
        )
        return StageOutput(prediction_result.risk_state, prediction_result)

    workflow_values: dict[str, Any] = {}
    workflow_state = GrievanceWorkflow({
        "Understanding": run_understanding,
        "Verification": run_verification,
        "Retrieval": run_retrieval,
        "Grouping": run_grouping,
        "Policy": run_policy,
        "Action": run_action,
        "Prediction": run_prediction,
    }).invoke({"reference_no": reference_no})
    result = workflow_state["results"]["Policy"]
    retrieval = workflow_state["results"]["Retrieval"]
    grouping = workflow_state["results"]["Grouping"]
    action_result = workflow_state["results"]["Action"]
    prediction = workflow_state["results"]["Prediction"]
    duplicate = db.get(DuplicateAssessment, grievance.id)
    assignment = db.get(CaseAssignment, grievance.id)
    action_events = db.scalars(
        select(OutboxEvent).where(OutboxEvent.grievance_id == grievance.id)
    ).all()
    memory_latency_ms = workflow_values["grouping_latency_ms"]
    action_latency_ms = workflow_values["action_latency_ms"]
    write_ai_audit(
        db,
        "INTAKE_CONFIRMED",
        draft.confidence,
        result["reason"],
        reference_no=reference_no,
        complaint_text=draft.current_text,
    )
    details.confirmed_at = datetime.now(timezone.utc)
    details.structured_data["status"] = "confirmed"
    db.commit()

    intake_metadata = (
        dict(intake_trace_state.safe_metadata) if intake_trace_state else {}
    )
    policy_reason_code = _policy_trace_reason_code(result)
    decision_started_at = time.perf_counter()
    decision_outcome = {
        "AUTO_PATH": "APPROVED_FOR_ROUTING",
        "ROUTE_TO_OFFICER": "OFFICER_ROUTING",
        "HUMAN_REVIEW": "HUMAN_REVIEW",
    }[result["decision"]]
    decision_latency_ms = max(
        0, round((time.perf_counter() - decision_started_at) * 1000)
    )
    duplicate_reason_code = (
        "SENSITIVE_MATTER"
        if grievance.sensitive
        else "LOCATION_UNVERIFIED"
        if duplicate.status == "SUGGESTED" and not duplicate.location_verified
        else "DUPLICATE"
        if duplicate.matched_grievance_id is not None
        else None
    )
    action_failed = any(event.status == "FAILED" for event in action_events)
    action_reason_code = (
        "ACTION_PENDING_APPROVAL"
        if action_result.state == "PENDING_HUMAN_APPROVAL"
        else "ACTION_SKIPPED"
        if action_result.state == "SKIPPED"
        else "ACTION_FAILED"
        if action_failed
        else "ACTION_COMPLETED"
    )
    trace_stages = [
        ("Intake", intake_metadata),
        ("Verification", {
            "status": intake_metadata.get("verification_status"),
            "human_review_required": intake_metadata.get(
                "verification_review_required", False
            ),
            "reason_codes": intake_metadata.get("verification_reason_codes", []),
            "confidence": intake_metadata.get("verification_confidence"),
            "evidence_status": intake_metadata.get("verification_evidence_status"),
        }),
        ("Retrieval", {
            "status": retrieval.status,
            "matching_mode": retrieval.matching_mode,
            "source_count": len(retrieval.evidence),
            "recommendation_codes": [item.code for item in retrieval.recommendations],
            "error_code": retrieval.error_code,
            "latency_ms": retrieval.latency_ms,
        }),
        ("Grouping", {
            "status": duplicate.status,
            "duplicate_status": duplicate.status,
            "matching_mode": grouping.matching_mode,
            "model": getattr(
                embedder,
                "model_name",
                "lexical-fallback" if embedding_error else None,
            ),
            "error_code": "EMBEDDING_UNAVAILABLE" if embedding_error else None,
            "case_id": duplicate.matched_grievance_id,
            "score": duplicate.score,
            "reason_code": duplicate_reason_code,
            "latency_ms": memory_latency_ms,
        }),
        ("Policy", {
            "status": "COMPLETED",
            "decision": result["decision"],
            "matched_rules": result["matched_rules"],
            "reason_code": policy_reason_code,
            "model": "rules",
            "latency_ms": policy_latency_ms,
        }),
        ("Decision", {
            "status": result["decision"],
            "decision": result["decision"],
            "outcome": decision_outcome,
            "reason_code": policy_reason_code,
            "latency_ms": decision_latency_ms,
        }),
        ("Action", {
            "status": (
                "PENDING_APPROVAL"
                if action_result.state == "PENDING_HUMAN_APPROVAL"
                else "SKIPPED"
                if action_result.state == "SKIPPED"
                else "FAILED"
                if action_failed
                else "COMPLETED"
            ),
            "action_codes": [
                *(["CASE_ASSIGNED"] if assignment is not None else []),
                *(event.event_type for event in action_events),
            ],
            "event_statuses": action_result.delivery_statuses,
            "reason_code": action_reason_code,
            "error_code": (
                "OUTBOUND_TIMEOUT"
                if any(
                    event.last_error and "Timeout" in event.last_error
                    for event in action_events
                )
                else "OUTBOUND_ERROR"
                if action_failed
                else None
            ),
            "latency_ms": action_latency_ms,
        }),
        ("Prediction", {
            "status": prediction.risk_state,
            "baseline_source": prediction.baseline_source,
            "historical_sample_size": prediction.historical_sample_size,
            "data_sufficiency": prediction.data_sufficiency,
            "escalation_recommended": prediction.escalation_recommended,
            "expected_days": prediction.expected_days,
            "latency_ms": prediction.latency_ms,
        }),
    ]
    emit_grievance_trace(trace_stages, sensitive=grievance.sensitive)

    return {
        "reference_no": reference_no,
        "ticket_access_token": ticket_token,
        "status": grievance.status,
        "decision": result["decision"],
        "workflow_status": workflow_state["workflow_status"],
        "workflow_stages": workflow_state["stage_statuses"],
        "already_confirmed": False,
    }


@app.post("/intake/drafts/{draft_id}/cancel")
def cancel_intake_draft(
    draft_id: str,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, _ = _draft_by_token(db, draft_id, authorization)
    if draft.status != "DRAFT":
        raise HTTPException(status_code=409, detail="Draft cannot be cancelled.")
    draft.status = "CANCELLED"
    db.commit()
    return {"draft_id": draft.id, "status": draft.status}


@app.get("/intake/tickets/{reference_no}/track")
def track_intake_ticket(
    reference_no: str,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    grievance, access = _authorized_ticket(db, reference_no, authorization)
    proposal = db.get(ResolutionProposal, grievance.id)
    return {
        "reference_no": grievance.reference_no,
        "status": grievance.status,
        "category_id": grievance.category_id,
        "decision": access.policy_decision,
        "urgency": access.urgency,
        "sensitive": grievance.sensitive,
        "location_verified": access.location_verified,
        "created_at": grievance.created_at,
        "proposal_text": proposal.proposal_text if proposal else None,
        "citizen_decision": proposal.citizen_decision if proposal else None,
    }


@app.post("/intake/tickets/{reference_no}/resolution/confirm")
def confirm_proposed_resolution(
    reference_no: str,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    grievance, _ = _authorized_ticket(db, reference_no, authorization)
    proposal = db.get(ResolutionProposal, grievance.id)
    if proposal is None:
        raise HTTPException(status_code=409, detail="There is no proposed resolution.")
    if proposal.citizen_decision == "CONFIRMED":
        return {
            "reference_no": reference_no,
            "status": grievance.status,
            "citizen_decision": proposal.citizen_decision,
        }
    if grievance.status != "RESOLUTION_PROPOSED" or proposal.citizen_decision != "AWAITING":
        raise HTTPException(status_code=409, detail="The proposed resolution is no longer open.")

    proposal.citizen_decision = "CONFIRMED"
    proposal.decided_at = datetime.now(timezone.utc)
    write_action_audit(
        db,
        "CITIZEN",
        "CITIZEN_CONFIRMED_RESOLUTION",
        grievance.reference_no,
        "Citizen explicitly confirmed the proposed resolution.",
    )
    db.commit()
    return {
        "reference_no": reference_no,
        "status": grievance.status,
        "citizen_decision": proposal.citizen_decision,
    }


@app.post("/intake/tickets/{reference_no}/resolution/dispute")
def dispute_proposed_resolution(
    reference_no: str,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    grievance, _ = _authorized_ticket(db, reference_no, authorization)
    proposal = db.get(ResolutionProposal, grievance.id)
    if proposal is None:
        raise HTTPException(status_code=409, detail="There is no proposed resolution.")
    if proposal.citizen_decision == "DISPUTED" and grievance.status == "REOPENED":
        return {
            "reference_no": reference_no,
            "status": grievance.status,
            "citizen_decision": proposal.citizen_decision,
        }
    if grievance.status != "RESOLUTION_PROPOSED" or proposal.citizen_decision != "AWAITING":
        raise HTTPException(status_code=409, detail="The proposed resolution is no longer open.")

    proposal.citizen_decision = "DISPUTED"
    proposal.decided_at = datetime.now(timezone.utc)
    try:
        transition_grievance(
            db,
            grievance,
            "REOPENED",
            actor="CITIZEN",
            action="CITIZEN_DISPUTED_RESOLUTION",
            reasoning="Citizen disputed the proposed resolution; case reopened.",
        )
    except InvalidStatusTransition as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    db.commit()
    return {
        "reference_no": reference_no,
        "status": grievance.status,
        "citizen_decision": proposal.citizen_decision,
    }


@app.post("/officer/auth/login")
def officer_login(request: OfficerLoginRequest, db: Session = Depends(get_db)):
    user = authenticate_user(db, request.username, request.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token, expires_at = create_login_session(db, user)
    db.commit()
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at,
        "username": user.username,
        "role": user.role,
    }


@app.post("/officer/auth/logout")
def officer_logout(
    authorization: str | None = Header(default=None),
    user: OfficerUser = Depends(current_officer),
    db: Session = Depends(get_db),
):
    token = authorization.removeprefix("Bearer ").strip() if authorization else ""
    revoke_login_session(db, token)
    db.commit()
    return {"status": "logged_out", "username": user.username}


@app.get("/officer/cases")
def officer_queue(
    status: str | None = Query(default=None),
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    if status and status not in {
        "AWAITING_CONFIRMATION", "SUBMITTED", "ASSIGNED", "IN_PROGRESS",
        "RESOLUTION_PROPOSED", "CLOSED", "REOPENED",
    }:
        raise HTTPException(status_code=422, detail="Unknown case status.")
    query = select(Grievance).order_by(Grievance.created_at.desc())
    if status:
        query = query.where(Grievance.status == status)
    else:
        query = query.where(Grievance.status != "CLOSED")

    now = effective_now(db)
    duration_samples, officer_loads = load_sla_reference_data(db)
    rows = db.scalars(query).all()
    cases = []
    for grievance in rows:
        access = db.get(TicketAccess, grievance.id)
        assignment = db.get(CaseAssignment, grievance.id)
        category = db.get(Category, grievance.category_id) if grievance.category_id else None
        if grievance.sensitive and user.role != "supervisor":
            summary = "Sensitive complaint; supervisor review required."
            summary_label = "Restricted"
        else:
            summary_source = (
                (access.description or access.english_text)
                if access is not None else None
            )
            summary = mask_text(summary_source or "Summary unavailable.")[:240]
            summary_label = "AI generated" if summary_source else "Unavailable"

        sla_metrics = calculate_sla_metrics(
            db,
            grievance,
            now,
            duration_samples=duration_samples,
            officer_loads=officer_loads,
        )
        sla_days_left = (
            math.ceil(sla_metrics["expected_days"] - sla_metrics["elapsed_days"])
            if sla_metrics["expected_days"] is not None else None
        )
        cases.append({
            "reference_no": grievance.reference_no,
            "summary": summary,
            "summary_label": summary_label,
            "sentiment": assignment.sentiment if assignment else "unknown",
            "confidence": access.confidence if access else None,
            "policy_gate_reason": (
                assignment.policy_reason if assignment
                else "Policy reason unavailable for this legacy case."
            ),
            "priority": (
                assignment.priority if assignment
                else category.default_priority if category else "UNKNOWN"
            ),
            "sla_days_left": sla_days_left,
            "sla_state": sla_metrics["risk_state"],
            "sla_historical_sample_size": sla_metrics["historical_sample_size"],
            "sla_expected_days": sla_metrics["expected_days"],
            "status": grievance.status,
            "sensitive": grievance.sensitive,
        })
    return cases


@app.get("/officer/approvals")
def officer_approval_queue(
    user: OfficerUser = Depends(require_roles("supervisor")),
    db: Session = Depends(get_db),
):
    approvals = db.scalars(
        select(ActionApproval)
        .where(ActionApproval.status == "PENDING")
        .order_by(ActionApproval.requested_at, ActionApproval.grievance_id)
    ).all()
    items = []
    for approval in approvals:
        grievance = db.get(Grievance, approval.grievance_id)
        if grievance is None:
            continue
        category = db.get(Category, grievance.category_id) if grievance.category_id else None
        items.append({
            "reference_no": grievance.reference_no,
            "category_id": grievance.category_id,
            "department_id": category.department_id if category else None,
            "sensitive": grievance.sensitive,
            "status": approval.status,
            "reason": approval.reason,
            "requested_at": approval.requested_at,
        })
    return items


@app.post("/officer/approvals/{reference_no}/resolve")
def resolve_action_approval(
    reference_no: str,
    request: ApprovalDecisionRequest,
    user: OfficerUser = Depends(require_roles("supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    approval = db.get(ActionApproval, grievance.id)
    if approval is None:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    if approval.status != "PENDING":
        raise HTTPException(status_code=409, detail="Approval request was already resolved.")

    if request.decision == "APPROVE":
        category = db.get(Category, grievance.category_id) if grievance.category_id else None
        department_id = request.department_id or (category.department_id if category else None)
        if not department_id:
            raise HTTPException(
                status_code=422,
                detail="Choose a department before approving this case.",
            )
        department = db.get(Department, department_id)
        if department is None:
            raise HTTPException(status_code=422, detail="Department does not exist.")
        if category is None or category.department_id != department_id:
            raise HTTPException(
                status_code=422,
                detail="The selected department does not match this case category.",
            )
        assignee = request.assignee or user.username
        action = _action_agent.execute(
            db,
            grievance,
            category,
            ActionRequest(
                grievance_id=grievance.id,
                reference_no=grievance.reference_no,
                category_id=grievance.category_id,
                department_id=department_id,
                assignee=assignee,
                sla_days=category.sla_days,
                decision="ROUTE_TO_OFFICER",
                sensitive=grievance.sensitive,
                approval_granted=True,
                sentiment="unknown",
                policy_reason="Routing authorized by supervisor approval.",
            ),
            adapter=getattr(app.state, "action_adapter", _default_action_adapter),
        )
        if action.state == "SKIPPED":
            raise HTTPException(status_code=409, detail=action.explanation)
        approval.status = "APPROVED"
    else:
        action = None
        approval.status = "REJECTED"

    approval.decided_by = user.username
    approval.decision_reason = request.reason or None
    approval.decided_at = datetime.now(timezone.utc)
    write_action_audit(
        db,
        user.username,
        f"ACTION_APPROVAL_{approval.status}",
        grievance.reference_no,
        request.reason or "Supervisor resolved the pending Action Agent request.",
    )
    db.commit()
    return {
        "reference_no": grievance.reference_no,
        "status": approval.status,
        "action_state": action.state if action is not None else None,
        "delivery_statuses": action.delivery_statuses if action is not None else [],
    }


@app.get("/officer/cases/{reference_no}")
def officer_case_detail(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role != "supervisor":
        raise HTTPException(
            status_code=403,
            detail="Sensitive case details are restricted to supervisors.",
        )
    if grievance.sensitive:
        write_action_audit(
            db,
            user.username,
            "SENSITIVE_CASE_VIEWED",
            grievance.reference_no,
            "Supervisor accessed the original text of a sensitive case.",
        )
        db.commit()

    access = db.get(TicketAccess, grievance.id)
    category = db.get(Category, grievance.category_id) if grievance.category_id else None
    assignment = db.get(CaseAssignment, grievance.id)
    proposal = db.get(ResolutionProposal, grievance.id)
    duplicate = db.get(DuplicateAssessment, grievance.id)
    duplicate_match = (
        db.get(Grievance, duplicate.matched_grievance_id)
        if duplicate and duplicate.matched_grievance_id else None
    )
    sla_alerts = db.scalars(
        select(SlaAlert)
        .where(SlaAlert.grievance_id == grievance.id)
        .order_by(SlaAlert.created_at, SlaAlert.id)
    ).all()
    sla_metrics = calculate_sla_metrics(db, grievance, effective_now(db))
    audit_rows = db.scalars(
        select(AuditLog)
        .where(AuditLog.reference_no == grievance.reference_no)
        .order_by(AuditLog.timestamp, AuditLog.id)
    ).all()
    outbox_rows = db.scalars(
        select(OutboxEvent)
        .where(OutboxEvent.grievance_id == grievance.id)
        .order_by(OutboxEvent.created_at, OutboxEvent.id)
    ).all()
    return {
        "reference_no": grievance.reference_no,
        "status": grievance.status,
        "original_text": grievance.original_text,
        "language": grievance.language,
        "category_id": grievance.category_id,
        "sensitive": grievance.sensitive,
        "identity_hiding": grievance.identity_hiding,
        "location": grievance.location,
        "confidence": access.confidence if access else None,
        "policy_decision": access.policy_decision if access else "HUMAN_REVIEW",
        "policy_gate_reason": (
            assignment.policy_reason if assignment
            else "Policy reason unavailable for this legacy case."
        ),
        "assignment": {
            "department_id": assignment.department_id if assignment else (
                category.department_id if category else None
            ),
            "assignee": assignment.assignee if assignment else (
                category.default_assignee if category else None
            ),
            "priority": assignment.priority if assignment else (
                category.default_priority if category else "UNKNOWN"
            ),
            "sla_days": assignment.sla_days if assignment else (
                category.sla_days if category else None
            ),
        },
        "categories": _category_candidates(db),
        "departments": [
            {"department_id": row.department_id, "department_name": row.department_name}
            for row in db.scalars(
                select(Department).order_by(Department.department_name)
            ).all()
        ],
        "resolution": {
            "proposal_text": proposal.proposal_text,
            "citizen_decision": proposal.citizen_decision,
            "revision": proposal.revision,
        } if proposal else None,
        "duplicate": {
            "status": duplicate.status,
            "incident_id": duplicate.incident_id,
            "matching_mode": (
                "LEXICAL_FALLBACK"
                if duplicate.reason.startswith("LEXICAL FALLBACK")
                else "E5_EMBEDDING"
                if duplicate.reason.startswith("E5 EMBEDDING")
                else "LEGACY_UNKNOWN"
            ),
            "model_name": (
                duplicate.reason.split("(", 1)[1].split(")", 1)[0]
                if duplicate.reason.startswith("E5 EMBEDDING (")
                else None
            ),
            "matched_reference": (
                duplicate_match.reference_no if duplicate_match else None
            ),
            "score": duplicate.score,
            "meaning_score": duplicate.meaning_score,
            "location_score": duplicate.location_score,
            "time_score": duplicate.time_score,
            "location_verified": duplicate.location_verified,
            "reason": duplicate.reason,
        } if duplicate else None,
        "sla": sla_metrics,
        "sla_alerts": [
            {
                "id": alert.id,
                "stage": alert.stage,
                "risk_state": alert.risk_state,
                "elapsed_days": alert.elapsed_days,
                "expected_days": alert.expected_days,
                "historical_sample_size": alert.historical_sample_size,
                "officer_load": alert.officer_load,
                "acknowledged_by": alert.acknowledged_by,
                "acknowledged_at": alert.acknowledged_at,
                "escalated_by": alert.escalated_by,
                "escalated_at": alert.escalated_at,
            }
            for alert in sla_alerts
        ],
        "audit_timeline": [
            {
                "actor": row.actor,
                "action": row.action,
                "reasoning": row.reasoning,
                "timestamp": row.timestamp,
            }
            for row in audit_rows
        ],
        "attachments": [
            {
                "id": row.id,
                "filename": row.original_filename,
                "media_type": row.media_type,
                "size_bytes": row.size_bytes,
                "created_at": row.created_at,
            }
            for row in db.scalars(
                select(ComplaintAttachment)
                .where(ComplaintAttachment.grievance_id == grievance.id)
                .order_by(ComplaintAttachment.created_at, ComplaintAttachment.id)
            ).all()
        ],
        "outbox": [
            {
                "id": row.id,
                "event_type": row.event_type,
                "status": row.status,
                "attempts": row.attempts,
                "last_error": row.last_error,
                "sent_at": row.sent_at,
            }
            for row in outbox_rows
        ],
    }


@app.post("/officer/cases/{reference_no}/duplicate/group")
def group_duplicate_case(
    reference_no: str,
    request: DuplicateGroupRequest,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    candidate = _case_by_reference(db, request.candidate_reference)
    if grievance.sensitive or candidate.sensitive:
        raise HTTPException(status_code=409, detail="Sensitive cases are excluded from duplicate grouping.")
    try:
        embedder, _embedding_error = _memory_embedder()
        assessment = group_case_with_candidate(
            db, grievance, candidate, embedder=embedder
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    write_action_audit(
        db,
        user.username,
        "DUPLICATE_CASE_GROUPED",
        grievance.reference_no,
        f"Officer grouped this case with {candidate.reference_no}.",
    )
    db.commit()
    return {
        "reference_no": grievance.reference_no,
        "incident_id": grievance.incident_id,
        "matched_reference": candidate.reference_no,
        "status": assessment.status,
        "score": assessment.score,
    }


@app.post("/officer/cases/{reference_no}/duplicate/ungroup")
def ungroup_duplicate_case(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role != "supervisor":
        raise HTTPException(status_code=403, detail="Sensitive cases require supervisor handling.")
    assessment = ungroup_case(db, grievance)
    write_action_audit(
        db,
        user.username,
        "DUPLICATE_CASE_UNGROUPED",
        grievance.reference_no,
        "Officer separated this case into its own incident.",
    )
    db.commit()
    return {
        "reference_no": grievance.reference_no,
        "incident_id": grievance.incident_id,
        "status": assessment.status,
    }


@app.get("/officer/cases/{reference_no}/attachments")
def officer_case_attachments(
    reference_no: str,
    _user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    rows = db.scalars(
        select(ComplaintAttachment)
        .where(ComplaintAttachment.grievance_id == grievance.id)
        .order_by(ComplaintAttachment.created_at, ComplaintAttachment.id)
    ).all()
    return [
        {
            "id": row.id,
            "filename": row.original_filename,
            "media_type": row.media_type,
            "size_bytes": row.size_bytes,
            "created_at": row.created_at,
        }
        for row in rows
    ]


@app.get("/officer/cases/{reference_no}/attachments/{attachment_id}/content")
def officer_download_attachment(
    reference_no: str,
    attachment_id: int,
    _user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    row = db.scalar(select(ComplaintAttachment).where(
        ComplaintAttachment.id == attachment_id,
        ComplaintAttachment.grievance_id == grievance.id,
    ))
    if row is None:
        raise HTTPException(status_code=404, detail="Attachment not found.")
    return FileResponse(
        attachment_path(row.storage_key),
        media_type=row.media_type,
        filename=row.original_filename,
        content_disposition_type="attachment",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@app.post("/officer/cases/{reference_no}/attachments/{attachment_id}/ocr")
def officer_extract_attachment_text(
    reference_no: str,
    attachment_id: int,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    row = db.scalar(select(ComplaintAttachment).where(
        ComplaintAttachment.id == attachment_id,
        ComplaintAttachment.grievance_id == grievance.id,
    ))
    if row is None:
        raise HTTPException(status_code=404, detail="Attachment not found.")
    extracted_text = extract_attachment_text(
        attachment_path(row.storage_key), row.media_type
    )
    write_action_audit(
        db,
        user.username,
        "ATTACHMENT_OCR_REVIEWED",
        grievance.reference_no,
        f"Officer extracted text from evidence file {row.id} for review.",
    )
    db.commit()
    return {
        "attachment_id": row.id,
        "text": extracted_text,
        "empty": not bool(extracted_text),
    }


@app.get("/officer/cases/{reference_no}/memory")
def similar_historical_cases(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive:
        return {
            "matches": [],
            "message": "No similar case: sensitive complaints are excluded from case memory.",
        }
    if not grievance.category_id:
        return {"matches": [], "message": "No similar case: category is unavailable."}
    embedder, embedding_error = _memory_embedder()
    if embedder is not None:
        reindexed = ensure_history_index_current(db, embedder)
    else:
        reindexed = False
    matches = search_case_memory(
        db,
        grievance.original_text,
        grievance.category_id,
        embedder=embedder,
        limit=5,
    )
    mode = "LEXICAL_FALLBACK" if embedder is None else "E5_EMBEDDING"
    return {
        "matches": matches,
        "matching_mode": mode,
        "model_name": config.MEMORY_EMBEDDING_MODEL if embedder is not None else None,
        "reindexed": reindexed,
        "message": (
            f"LEXICAL FALLBACK ({embedding_error}); duplicates are suggestion-only. "
            if embedder is None
            else ""
        ) + ("Similar historical cases found." if matches else "No similar case."),
    }


@app.get("/officer/sla/clock")
def get_sla_clock(
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    clock = db.get(SlaTestClock, 1)
    return {
        "label": "TEST CLOCK",
        "enabled": bool(clock and clock.enabled),
        "frozen_at": clock.frozen_at if clock else None,
        "effective_now": effective_now(db),
        "updated_by": clock.updated_by if clock else None,
    }


@app.post("/officer/sla/test-clock")
def set_sla_test_clock(
    request: SlaTestClockRequest,
    user: OfficerUser = Depends(require_roles("supervisor")),
    db: Session = Depends(get_db),
):
    clock = db.get(SlaTestClock, 1)
    if clock is None:
        clock = SlaTestClock(id=1)
    clock.enabled = request.enabled
    clock.frozen_at = (
        _safe_time(request.frozen_at or datetime.now(timezone.utc))
        if request.enabled else None
    )
    clock.updated_by = user.username
    clock.updated_at = datetime.now(timezone.utc)
    db.add(clock)
    write_action_audit(
        db,
        user.username,
        "SLA_TEST_CLOCK_UPDATED",
        "SYSTEM",
        (
            f"Supervisor {'enabled' if request.enabled else 'disabled'} the clearly "
            f"labelled SLA test clock."
        ),
    )
    db.commit()
    return {
        "label": "TEST CLOCK",
        "enabled": clock.enabled,
        "frozen_at": clock.frozen_at,
        "effective_now": effective_now(db),
    }


@app.post("/officer/sla/run")
def run_sla_job(
    user: OfficerUser = Depends(require_roles("supervisor")),
    db: Session = Depends(get_db),
):
    result = run_sla_monitor(db)
    result["effective_now"] = effective_now(db).isoformat()
    return result


@app.get("/officer/sla/alerts")
def sla_alert_queue(
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    alerts = db.scalars(
        select(SlaAlert).order_by(SlaAlert.created_at.desc(), SlaAlert.id.desc())
    ).all()
    rows = []
    for alert in alerts:
        grievance = db.get(Grievance, alert.grievance_id)
        if grievance is None or (grievance.sensitive and user.role != "supervisor"):
            continue
        rows.append({
            "id": alert.id,
            "reference_no": grievance.reference_no,
            "stage": alert.stage,
            "risk_state": alert.risk_state,
            "elapsed_days": alert.elapsed_days,
            "expected_days": alert.expected_days,
            "historical_sample_size": alert.historical_sample_size,
            "officer_load": alert.officer_load,
            "acknowledged_by": alert.acknowledged_by,
            "acknowledged_at": alert.acknowledged_at,
            "escalated_by": alert.escalated_by,
            "escalated_at": alert.escalated_at,
        })
    clock = db.get(SlaTestClock, 1)
    return {
        "label": "TEST CLOCK ACTIVE" if clock and clock.enabled else None,
        "effective_now": effective_now(db),
        "alerts": rows,
    }


@app.post("/officer/sla/alerts/{alert_id}/acknowledge")
def acknowledge_sla_alert(
    alert_id: int,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    alert = db.get(SlaAlert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="SLA alert not found.")
    grievance = db.get(Grievance, alert.grievance_id)
    if grievance.sensitive and user.role != "supervisor":
        raise HTTPException(status_code=403, detail="Sensitive case alerts require a supervisor.")
    if alert.acknowledged_at is None:
        alert.acknowledged_by = user.username
        alert.acknowledged_at = datetime.now(timezone.utc)
        db.add(alert)
        write_action_audit(
            db, user.username, "SLA_ALERT_ACKNOWLEDGED", grievance.reference_no,
            f"{alert.risk_state} alert acknowledged for stage {alert.stage}.",
        )
        db.commit()
    return {
        "alert_id": alert.id,
        "risk_state": alert.risk_state,
        "acknowledged_by": alert.acknowledged_by,
        "acknowledged_at": alert.acknowledged_at,
    }


@app.post("/officer/sla/alerts/{alert_id}/escalate")
def escalate_sla_alert(
    alert_id: int,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    alert = db.get(SlaAlert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="SLA alert not found.")
    grievance = db.get(Grievance, alert.grievance_id)
    if grievance.sensitive and user.role != "supervisor":
        raise HTTPException(status_code=403, detail="Sensitive case alerts require a supervisor.")
    if alert.escalated_at is None:
        alert.escalated_by = user.username
        alert.escalated_at = datetime.now(timezone.utc)
        db.add(alert)
        write_action_audit(
            db, user.username, "SLA_ALERT_ESCALATED", grievance.reference_no,
            f"{alert.risk_state} alert escalated for stage {alert.stage}.",
        )
        db.commit()
    return {
        "alert_id": alert.id,
        "risk_state": alert.risk_state,
        "escalated_by": alert.escalated_by,
        "escalated_at": alert.escalated_at,
    }


@app.get("/officer/recurrence")
def recurrence_queue(
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    signals = db.scalars(
        select(RecurrenceSignal)
        .where(RecurrenceSignal.incident_count >= config.RECURRENCE_MIN_CASES)
        .order_by(RecurrenceSignal.incident_count.desc(), RecurrenceSignal.updated_at.desc())
    ).all()
    return [
        {
            "id": signal.id,
            "category_id": signal.category_id,
            "location": signal.location_label,
            "period_start": signal.period_start,
            "period_end": signal.period_end,
            "case_count": signal.case_count,
            "incident_count": signal.incident_count,
            "acknowledged_by": signal.acknowledged_by,
            "acknowledged_at": signal.acknowledged_at,
        }
        for signal in signals
    ]


@app.post("/officer/recurrence/{signal_id}/acknowledge")
def acknowledge_recurrence(
    signal_id: int,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    signal = db.get(RecurrenceSignal, signal_id)
    if signal is None or not recurrence_signal_is_active(signal):
        raise HTTPException(status_code=404, detail="Recurrence signal not found.")
    if signal.acknowledged_at is None:
        signal.acknowledged_by = user.username
        signal.acknowledged_at = datetime.now(timezone.utc)
        db.add(signal)
        write_action_audit(
            db,
            user.username,
            "RECURRENCE_ACKNOWLEDGED",
            "SYSTEM",
            (
                f"Recurrence signal for category {signal.category_id} was acknowledged; "
                f"{signal.incident_count} distinct incidents are in the period."
            ),
        )
        db.commit()
    return {
        "signal_id": signal.id,
        "acknowledged_by": signal.acknowledged_by,
        "acknowledged_at": signal.acknowledged_at,
    }


@app.post("/officer/cases/{reference_no}/reassign")
def reassign_case(
    reference_no: str,
    request: ReassignRequest,
    user: OfficerUser = Depends(require_roles("supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.status == "CLOSED":
        raise HTTPException(status_code=409, detail="Closed cases cannot be reassigned.")
    department = db.get(Department, request.department_id)
    if department is None:
        raise HTTPException(status_code=422, detail="Department does not exist.")

    assignment = db.get(CaseAssignment, grievance.id)
    category = db.get(Category, grievance.category_id) if grievance.category_id else None
    next_revision = assignment.revision + 1 if assignment else 1
    if assignment is None:
        assignment = CaseAssignment(
            grievance_id=grievance.id,
            priority=category.default_priority if category else "NORMAL",
            sentiment="unknown",
            policy_reason="Assignment updated by supervisor.",
            sla_days=category.sla_days if category else None,
            revision=next_revision,
        )
    assignment.department_id = department.department_id
    assignment.assignee = request.assignee
    assignment.revision = next_revision
    if assignment.sla_days:
        assignment.due_at = datetime.now(timezone.utc) + timedelta(days=assignment.sla_days)
    db.add(assignment)
    if grievance.status == "SUBMITTED":
        try:
            transition_grievance(
                db, grievance, "ASSIGNED", actor=user.username,
                action="CASE_ASSIGNED", reasoning="Supervisor assigned the case.",
            )
        except InvalidStatusTransition as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
    write_action_audit(
        db, user.username, "CASE_REASSIGNED", grievance.reference_no,
        f"Assignment revision {next_revision} set for department {department.department_id}.",
    )
    event = enqueue_event(
        db,
        grievance,
        "WORK_ORDER",
        f"case:{grievance.id}:assignment:{next_revision}:work-order",
        {
            "reference_no": grievance.reference_no,
            "department_id": department.department_id,
            "category_id": grievance.category_id,
            "priority": assignment.priority,
        },
    )
    dispatched = dispatch_event(
        db, event, getattr(app.state, "action_adapter", _default_action_adapter)
    )
    db.commit()
    return {
        "reference_no": grievance.reference_no,
        "department_id": assignment.department_id,
        "assignee": assignment.assignee,
        "status": grievance.status,
        "outbox_status": dispatched.status,
    }


@app.post("/officer/cases/{reference_no}/claim")
def claim_case(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role != "supervisor":
        raise HTTPException(status_code=403, detail="Sensitive cases require supervisor handling.")
    if grievance.status != "SUBMITTED":
        raise HTTPException(status_code=409, detail="Only submitted cases can be claimed.")
    category = db.get(Category, grievance.category_id) if grievance.category_id else None
    if category is None or not category.department_id:
        raise HTTPException(
            status_code=409,
            detail="A supervisor must set a valid category and department before claiming this case.",
        )

    assignment = db.get(CaseAssignment, grievance.id)
    revision = assignment.revision + 1 if assignment else 1
    if assignment is None:
        assignment = CaseAssignment(
            grievance_id=grievance.id,
            priority=category.default_priority,
            sentiment="unknown",
            policy_reason="Legacy case claimed by an authorized officer.",
            sla_days=category.sla_days,
            revision=revision,
        )
    assignment.department_id = category.department_id
    assignment.assignee = user.username
    assignment.priority = category.default_priority
    assignment.sla_days = category.sla_days
    assignment.due_at = datetime.now(timezone.utc) + timedelta(days=category.sla_days)
    assignment.revision = revision
    db.add(assignment)

    try:
        transition_grievance(
            db,
            grievance,
            "ASSIGNED",
            actor=user.username,
            action="CASE_CLAIMED",
            reasoning="Officer claimed the submitted case for the category department.",
        )
        transition_grievance(
            db,
            grievance,
            "IN_PROGRESS",
            actor=user.username,
            action="CASE_WORK_STARTED",
            reasoning="Officer started work on the claimed case.",
        )
    except InvalidStatusTransition as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    work_order = enqueue_event(
        db,
        grievance,
        "WORK_ORDER",
        f"case:{grievance.id}:assignment:{revision}:work-order",
        {
            "reference_no": grievance.reference_no,
            "department_id": assignment.department_id,
            "category_id": grievance.category_id,
            "priority": assignment.priority,
        },
    )
    citizen_message = enqueue_event(
        db,
        grievance,
        "CITIZEN_MESSAGE",
        f"case:{grievance.id}:assignment:{revision}:citizen-message",
        {
            "reference_no": grievance.reference_no,
            "channel": "EMAIL_WHATSAPP_SIMULATION",
            "message": "An officer has started working on your grievance.",
        },
    )
    adapter = getattr(app.state, "action_adapter", _default_action_adapter)
    dispatch_event(db, work_order, adapter)
    dispatch_event(db, citizen_message, adapter)
    db.commit()
    return {
        "reference_no": grievance.reference_no,
        "status": grievance.status,
        "department_id": assignment.department_id,
        "assignee": assignment.assignee,
    }


@app.post("/officer/cases/{reference_no}/start-work")
def start_case_work(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role != "supervisor":
        raise HTTPException(status_code=403, detail="Sensitive cases require supervisor handling.")
    try:
        transition_grievance(
            db,
            grievance,
            "IN_PROGRESS",
            actor=user.username,
            action="CASE_WORK_STARTED",
            reasoning="Officer started work on the assigned case.",
        )
    except InvalidStatusTransition as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    db.commit()
    return {"reference_no": grievance.reference_no, "status": grievance.status}


@app.post("/officer/cases/{reference_no}/category")
def change_case_category(
    reference_no: str,
    request: CategoryChangeRequest,
    user: OfficerUser = Depends(require_roles("supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.status == "CLOSED":
        raise HTTPException(status_code=409, detail="Closed cases cannot be recategorized.")
    category = db.get(Category, request.category_id)
    if category is None:
        raise HTTPException(status_code=422, detail="Category does not exist.")
    access = db.get(TicketAccess, grievance.id)
    if access is None:
        raise HTTPException(status_code=409, detail="Case has no intake policy record.")

    previous_category = grievance.category_id
    result = evaluate_policy(
        category_id=category.category_id,
        confidence=None if access.llm_failed else access.confidence,
        complaint_text=grievance.original_text,
        safety_flags=access.safety_flags,
        category=category,
    )
    if access.llm_failed:
        result["decision"] = "HUMAN_REVIEW"
        result["reason"] = "Intake processing failed; human review is required."

    grievance.category_id = category.category_id
    grievance.sensitive = grievance.sensitive or result["sensitive"]
    grievance.identity_hiding = grievance.identity_hiding or result["identity_hiding"]
    access.policy_decision = _stricter_decision(access.policy_decision, result["decision"])

    assignment = db.get(CaseAssignment, grievance.id)
    revision = assignment.revision + 1 if assignment else 1
    if assignment is None:
        assignment = CaseAssignment(
            grievance_id=grievance.id,
            priority="NORMAL",
            sentiment="unknown",
            policy_reason=result["reason"],
            revision=revision,
        )
    assignment.department_id = result["department_id"]
    assignment.assignee = result["assignee"]
    assignment.priority = (
        "CRITICAL" if result["urgent_alert"] else category.default_priority
    )
    assignment.policy_reason = result["reason"]
    assignment.sla_days = result["sla_days"]
    assignment.due_at = (
        datetime.now(timezone.utc) + timedelta(days=result["sla_days"])
        if result["sla_days"] else None
    )
    assignment.revision = revision
    db.add_all([grievance, access, assignment])

    if result["department_id"] and grievance.status == "SUBMITTED":
        try:
            transition_grievance(
                db, grievance, "ASSIGNED", actor=user.username,
                action="CASE_ASSIGNED", reasoning="Category policy supplied a department.",
            )
        except InvalidStatusTransition as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    write_action_audit(
        db, user.username, "CASE_CATEGORY_CHANGED", grievance.reference_no,
        f"Category changed from {previous_category or 'unknown'} to {category.category_id}; "
        f"policy decision {access.policy_decision}.",
    )
    write_ai_audit(
        db, "POLICY_REEVALUATED", access.confidence, result["reason"],
        reference_no=grievance.reference_no, complaint_text=grievance.original_text,
    )
    work_order = enqueue_event(
        db,
        grievance,
        "WORK_ORDER",
        f"case:{grievance.id}:assignment:{revision}:work-order",
        {
            "reference_no": grievance.reference_no,
            "department_id": assignment.department_id,
            "category_id": grievance.category_id,
            "priority": assignment.priority,
        },
    )
    dispatch_event(
        db, work_order, getattr(app.state, "action_adapter", _default_action_adapter)
    )
    db.commit()
    return {
        "reference_no": grievance.reference_no,
        "category_id": grievance.category_id,
        "decision": access.policy_decision,
        "sensitive": grievance.sensitive,
        "identity_hiding": grievance.identity_hiding,
        "matched_rules": result["matched_rules"],
    }


@app.post("/officer/cases/{reference_no}/resolution")
def propose_resolution(
    reference_no: str,
    request: ResolutionRequest,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role != "supervisor":
        raise HTTPException(status_code=403, detail="Sensitive cases require supervisor handling.")
    if grievance.status not in {"ASSIGNED", "IN_PROGRESS", "REOPENED"}:
        raise HTTPException(status_code=409, detail="Case is not ready for a resolution proposal.")

    proposal = db.get(ResolutionProposal, grievance.id)
    revision = proposal.revision + 1 if proposal else 1
    if proposal is None:
        proposal = ResolutionProposal(
            grievance_id=grievance.id,
            proposal_text=request.proposal_text,
            proposed_by=user.username,
            citizen_decision="AWAITING",
            revision=revision,
        )
    else:
        proposal.proposal_text = request.proposal_text
        proposal.proposed_by = user.username
        proposal.proposed_at = datetime.now(timezone.utc)
        proposal.citizen_decision = "AWAITING"
        proposal.decided_at = None
        proposal.revision = revision
    db.add(proposal)
    try:
        transition_grievance(
            db, grievance, "RESOLUTION_PROPOSED", actor=user.username,
            action="RESOLUTION_PROPOSED",
            reasoning=f"Resolution proposal revision {revision} awaits citizen response.",
        )
    except InvalidStatusTransition as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    notification = enqueue_event(
        db,
        grievance,
        "CITIZEN_MESSAGE",
        f"case:{grievance.id}:resolution:{revision}:citizen-message",
        {
            "reference_no": grievance.reference_no,
            "channel": "EMAIL_WHATSAPP_SIMULATION",
            "message": "A resolution is ready for your review.",
        },
    )
    dispatch_event(
        db, notification, getattr(app.state, "action_adapter", _default_action_adapter)
    )
    db.commit()
    return {
        "reference_no": grievance.reference_no,
        "status": grievance.status,
        "citizen_decision": proposal.citizen_decision,
        "revision": proposal.revision,
    }


@app.post("/officer/cases/{reference_no}/close")
def officer_close_case(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role != "supervisor":
        raise HTTPException(status_code=403, detail="Sensitive cases require supervisor handling.")
    proposal = db.get(ResolutionProposal, grievance.id)
    if proposal is None or proposal.citizen_decision != "CONFIRMED":
        raise HTTPException(
            status_code=409,
            detail="Explicit citizen confirmation is required before closing.",
        )
    try:
        close_grievance(db, grievance, user.username)
    except (InvalidStatusTransition, PermissionError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    db.commit()
    return {"reference_no": grievance.reference_no, "status": grievance.status}


@app.post("/officer/outbox/{event_id}/retry")
def retry_outbox_delivery(
    event_id: int,
    user: OfficerUser = Depends(require_roles("supervisor")),
    db: Session = Depends(get_db),
):
    event = db.get(OutboxEvent, event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Outbox event not found.")
    if event.status == "SENT":
        raise HTTPException(status_code=409, detail="This outbox event was already sent.")
    dispatched = retry_event(
        db, event, getattr(app.state, "action_adapter", _default_action_adapter)
    )
    write_action_audit(
        db,
        user.username,
        "OUTBOX_RETRY",
        db.get(Grievance, event.grievance_id).reference_no,
        f"Supervisor retried {event.event_type}; current delivery status is {dispatched.status}.",
    )
    db.commit()
    return {
        "event_id": dispatched.id,
        "status": dispatched.status,
        "attempts": dispatched.attempts,
        "last_error": dispatched.last_error,
    }
