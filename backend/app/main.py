import asyncio
import hashlib
import hmac
import math
import secrets
import time
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from app.core import config
from app.agents.action import (
    MockOutboundAdapter,
    assign_after_confirmation,
    dispatch_event,
    enqueue_event,
    retry_event,
)
from app.agents.duplicates import (
    assess_duplicate,
    group_case_with_candidate,
    ungroup_case,
)
from app.agents.intake import IntakeAgent
from app.agents.policy import evaluate_policy, requires_sensitive_review
from app.core.audit import write_action_audit, write_ai_audit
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
from app.core.extensions import (
    active_policy,
    activate_policy,
    record_security_event,
    required_fields_for_complaint,
)
from app.core.coordination import (
    create_department_task,
    refresh_task_readiness,
    transfer_department_task,
)
from app.core.evidence import compare_evidence, store_evidence
from app.core.predictive import analyze_hotspots
from app.core.escalation import (
    escalate_missed_sla,
    process_breached_alert_escalations,
    reopen_for_dispute,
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
    CaseAssignment,
    CasePolicySnapshot,
    Category,
    Department,
    DuplicateAssessment,
    DepartmentTask,
    DepartmentTransfer,
    EscalationEvent,
    EvidenceComparison,
    HotspotAnalysis,
    Grievance,
    IntakeDraft,
    IntakeTraceState,
    OfficerUser,
    OutboxEvent,
    PendingSubmission,
    PolicyAuditLog,
    PolicyVersion,
    RepairEvidence,
    RecurrenceSignal,
    ResolutionProposal,
    SecurityEvent,
    SlaAlert,
    SlaTestClock,
    TicketAccess,
    install_audit_append_only,
)
from app.db.session import SessionLocal, engine
from app.db.reindex_memory import ensure_history_index_current
from app.db.migrations import migrate_database


@asynccontextmanager
async def lifespan(application: FastAPI):
    database_engine = getattr(application.state, "database_engine", engine)
    install_audit_append_only(database_engine)
    migrate_database(database_engine)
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


app = FastAPI(title="District Grievance API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Authorization", "Content-Type"],
)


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
        result = run_sla_monitor(session)
        escalated = process_breached_alert_escalations(session, effective_now(session))
        result["sla_escalations"] = escalated
        return result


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


class PolicyActivateRequest(BaseModel):
    payload: dict


class DepartmentTaskRequest(BaseModel):
    department_id: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=1, max_length=300)
    owner: str = Field(min_length=1, max_length=160)
    due_at: datetime
    depends_on_task_id: int | None = None
    priority: str = "NORMAL"


class DepartmentTaskTransferRequest(BaseModel):
    to_department_id: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=500)
    progress_made: bool = False


class EvidenceUploadRequest(BaseModel):
    evidence_type: str = Field(min_length=1, max_length=40)
    file_name: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(min_length=1, max_length=100)
    payload: str = Field(min_length=1, max_length=20_000_000)
    gps_lat: float | None = None
    gps_lon: float | None = None
    captured_at: datetime | None = None


class EvidenceCompareRequest(BaseModel):
    original_evidence_id: int
    submitted_evidence_id: int


class PendingSubmissionOwnerRequest(BaseModel):
    owner_token: str = Field(pattern=r"^[0-9a-f]{64}$")


class PendingSubmissionRequest(PendingSubmissionOwnerRequest):
    idempotency_key: str = Field(min_length=1, max_length=200)
    citizen_id: str = Field(min_length=1, max_length=200)
    payload: dict


class PendingSubmissionRetryRequest(PendingSubmissionOwnerRequest):
    pass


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


_IDENTITY_ACCESS_ROLES = frozenset({"supervisor", "senior_officer", "administrator"})


def _identity_hidden_from_user(grievance: Grievance, user: OfficerUser) -> bool:
    return (
        grievance.identity_hiding is not False
        and user.role not in _IDENTITY_ACCESS_ROLES
    )


def _ensure_sensitive_case_access(
    grievance: Grievance,
    user: OfficerUser,
) -> None:
    if grievance.sensitive and user.role not in _IDENTITY_ACCESS_ROLES:
        raise HTTPException(
            status_code=403,
            detail="Sensitive cases require supervisor handling.",
        )


def _agent() -> IntakeAgent:
    return getattr(app.state, "intake_agent", _intake_agent)


_intake_agent = IntakeAgent()
_default_action_adapter = MockOutboundAdapter()


def _category_candidates(db: Session) -> list[dict[str, str]]:
    rows = db.scalars(select(Category).order_by(Category.category_id)).all()
    return [
        {
            "category_id": row.category_id,
            "category": row.category,
            "subcategory": row.subcategory,
        }
        for row in rows
    ]


def _draft_by_token(
    db: Session,
    draft_id: str,
    authorization: str | None,
) -> tuple[IntakeDraft, str]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=404, detail="Draft not found.")
    token = authorization.removeprefix("Bearer ").strip()
    draft = db.get(IntakeDraft, draft_id)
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


_PENDING_OWNER_HASH_FIELD = "__owner_token_sha256"


def _pending_submission_by_owner(
    db: Session,
    idempotency_key: str,
    owner_token: str,
    *,
    citizen_id: str | None = None,
    pending: PendingSubmission | None = None,
) -> PendingSubmission:
    if pending is None:
        pending = db.scalar(
            select(PendingSubmission).where(
                PendingSubmission.idempotency_key == idempotency_key
            )
        )
    payload = pending.payload if pending is not None else None
    stored_hash = (
        payload.get(_PENDING_OWNER_HASH_FIELD)
        if isinstance(payload, dict)
        else None
    )
    token_hash = hashlib.sha256(owner_token.encode("utf-8")).hexdigest()
    if (
        pending is None
        or not isinstance(stored_hash, str)
        or not hmac.compare_digest(stored_hash, token_hash)
        or (citizen_id is not None and pending.citizen_id != citizen_id)
    ):
        raise HTTPException(status_code=404, detail="Pending submission not found.")
    return pending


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


def _run_intake(
    db: Session,
    draft: IntakeDraft,
    *,
    result: dict | None = None,
    submission_id: str | None = None,
    elapsed_before_ms: int = 0,
) -> None:
    started_at = time.perf_counter()
    if result is None:
        latest_user_text = next(
            (
                message["content"]
                for message in reversed(draft.conversation)
                if message.get("role") == "user"
            ),
            draft.current_text,
        )
        record_security_event(
            db,
            text=latest_user_text,
            reference_no=None,
            actor="CITIZEN",
        )
        result = _agent().process(
            draft.current_text,
            _category_candidates(db),
            conversation=draft.conversation,
            preferred_language=draft.preferred_language or None,
            questions_asked=draft.questions_asked,
        )
    _apply_intake_result(draft, result)
    required_fields = required_fields_for_complaint(db)
    values = {
        "description": draft.description,
        "location": (
            (draft.location or {}).get("value")
            if isinstance(draft.location, dict) else None
        ),
        "urgency": draft.urgency,
        "photos": None,
    }
    previous_policy_missing = {
        item.removeprefix("policy_required:")
        for item in draft.missing_details
        if item.startswith("policy_required:")
    }
    missing_policy_fields = [
        field for field in required_fields
        if not values.get(field)
    ]
    draft.missing_details = [
        item for item in draft.missing_details
        if not item.startswith("policy_required:")
    ] + [f"policy_required:{field}" for field in missing_policy_fields]
    new_missing_fields = [
        field for field in missing_policy_fields
        if field not in previous_policy_missing
    ]
    if new_missing_fields:
        labels = {
            "description": "a description of the issue",
            "location": "the affected location",
            "urgency": "the urgency of the issue",
            "photos": "a photo of the issue",
        }
        previous_question = draft.question
        if (
            previous_question
            and draft.conversation
            and draft.conversation[-1] == {
                "role": "assistant",
                "content": previous_question,
            }
        ):
            draft.conversation.pop()
        draft.question = (
            "Please provide the newly required information: "
            + ", ".join(labels[field] for field in new_missing_fields)
            + "."
        )
        if draft.question not in draft.questions_asked and len(draft.questions_asked) < 3:
            draft.questions_asked.append(draft.question)
            draft.conversation.append({"role": "assistant", "content": draft.question})
    elapsed_ms = max(
        0,
        elapsed_before_ms + round((time.perf_counter() - started_at) * 1000),
    )
    trace_state = db.get(IntakeTraceState, draft.id)
    metadata = dict(trace_state.safe_metadata) if trace_state else {}
    if submission_id:
        metadata["submission_group_id"] = submission_id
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
    })
    if trace_state is None:
        trace_state = IntakeTraceState(draft_id=draft.id, safe_metadata=metadata)
    else:
        trace_state.safe_metadata = metadata
    db.add(trace_state)


def _policy_trace_reason_code(result: dict) -> str:
    rules = set(result.get("matched_rules", ()))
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


def _draft_payload(draft: IntakeDraft) -> dict:
    selected_issue = (
        draft.candidate_issues[draft.selected_issue_index]
        if draft.selected_issue_index is not None
        and 0 <= draft.selected_issue_index < len(draft.candidate_issues)
        else {}
    )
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
        "evidence": selected_issue.get("evidence"),
        "confidence": draft.confidence,
        "human_review_required": (
            draft.category_id is None
            or draft.confidence is None
            or draft.confidence < config.CONFIDENCE_THRESHOLD
            or draft.llm_failed
        ),
        "safety_flags": draft.safety_flags,
        "emergency_number": 112 if has_immediate_danger(draft.safety_flags) else None,
        "llm_failed": draft.llm_failed,
        "question": draft.question,
        "questions_asked": draft.questions_asked,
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
        result["matched_rules"],
    )
    db.commit()
    return result


@app.post("/intake/drafts")
def start_intake_draft(request: DraftStartRequest, db: Session = Depends(get_db)):
    submission_id = secrets.token_urlsafe(18)
    record_security_event(
        db,
        text=request.text,
        reference_no=None,
        actor="CITIZEN",
    )
    intake_started_at = time.perf_counter()
    result = _agent().process(
        request.text,
        _category_candidates(db),
        preferred_language=request.language or None,
    )
    intake_elapsed_ms = max(
        0, round((time.perf_counter() - intake_started_at) * 1000)
    )
    problem_results = result.get("problem_drafts") or [result]
    created_drafts = []
    for problem_result in problem_results:
        access_token = secrets.token_urlsafe(32)
        issue_text = (
            request.text
            if len(problem_results) == 1
            else problem_result.get("issue_text") or request.text
        )
        draft = IntakeDraft(
            id=secrets.token_urlsafe(18),
            access_token_hash=hashlib.sha256(access_token.encode("utf-8")).hexdigest(),
            original_text=request.text,
            current_text=issue_text,
            preferred_language=request.language or "",
            conversation=[],
            questions_asked=[],
            safety_flags=[],
        )
        db.add(draft)
        db.flush()
        _run_intake(
            db,
            draft,
            result=problem_result,
            submission_id=submission_id,
            elapsed_before_ms=intake_elapsed_ms,
        )
        created_drafts.append({
            "access_token": access_token,
            "draft": _draft_payload(draft),
        })
    db.commit()
    return {
        **created_drafts[0],
        "submission_id": submission_id,
        "drafts": created_drafts,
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
    draft.conversation.append({"role": "user", "content": request.text})
    draft.question = None
    _run_intake(db, draft)
    db.commit()
    return {"draft": _draft_payload(draft)}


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
    _run_intake(db, draft)
    db.commit()
    return {"draft": _draft_payload(draft)}


@app.post("/intake/drafts/{draft_id}/confirm")
def confirm_intake_draft(
    draft_id: str,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, draft_token = _draft_by_token(db, draft_id, authorization)
    db.refresh(draft, with_for_update=True)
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
    policy = active_policy(db)
    missing_policy_fields = [
        item.removeprefix("policy_required:")
        for item in draft.missing_details
        if item.startswith("policy_required:")
    ]
    if policy is not None and missing_policy_fields:
        raise HTTPException(
            status_code=409,
            detail="Provide the newly required complaint information before confirmation.",
        )
    draft.status = "CONFIRMING"
    db.flush()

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

    memory_started_at = time.perf_counter()
    embedder, embedding_error = (
        _memory_embedder() if not grievance.sensitive else (None, None)
    )
    duplicate = assess_duplicate(
        db,
        grievance,
        embedder=embedder,
        embedding_error=embedding_error,
    )
    memory_latency_ms = max(
        0, round((time.perf_counter() - memory_started_at) * 1000)
    )

    policy_started_at = time.perf_counter()
    result = evaluate_policy(
        category_id=draft.category_id,
        confidence=None if draft.llm_failed else draft.confidence,
        complaint_text=draft.current_text,
        safety_flags=draft.safety_flags,
        category=category,
    )
    policy_assignment = (
        policy.payload.get("department_assignments", {}).get(
            draft.category_id or "", {}
        )
        if policy is not None else {}
    )
    if policy_assignment:
        result["department_id"] = policy_assignment["department_id"]
        result["sla_days"] = policy_assignment["sla_days"]
        result["assignee"] = policy_assignment.get("assignee") or (
            category.default_assignee if category else None
        )
        result["reason"] = (
            f"{result['reason']} Active policy {policy.version} supplied department "
            "and SLA rules."
        )
    if draft.llm_failed:
        result["decision"] = "HUMAN_REVIEW"
        result["reason"] = "Intake processing failed; human review is required."
    grievance.sensitive = grievance.sensitive or result["sensitive"]
    grievance.identity_hiding = (
        grievance.identity_hiding or result["identity_hiding"]
    )
    policy_latency_ms = max(
        0, round((time.perf_counter() - policy_started_at) * 1000)
    )

    ticket_token = _ticket_token(draft_token, draft.id)
    access = TicketAccess(
        ticket_id=grievance.id,
        access_token_hash=hashlib.sha256(ticket_token.encode("utf-8")).hexdigest(),
        english_text=draft.english_text,
        description=draft.description,
        urgency=draft.urgency,
        location_verified=bool(draft.location and draft.location.get("verified")),
        policy_decision=result["decision"],
        confidence=draft.confidence,
        llm_failed=draft.llm_failed,
        safety_flags=draft.safety_flags,
    )
    db.add(access)
    draft.status = "CONFIRMED"
    draft.ticket_id = grievance.id
    if policy is not None:
        db.add(CasePolicySnapshot(
            grievance_id=grievance.id,
            policy_version=policy.version,
            policy_payload=policy.payload,
            required_fields=list(policy.payload.get("required_fields", [])),
        ))
    selected_issue = (
        draft.candidate_issues[draft.selected_issue_index]
        if draft.selected_issue_index is not None
        and 0 <= draft.selected_issue_index < len(draft.candidate_issues)
        else {}
    )
    action_started_at = time.perf_counter()
    assignment = assign_after_confirmation(
        db,
        grievance,
        category,
        result,
        sentiment=selected_issue.get("sentiment", "unknown"),
        adapter=getattr(app.state, "action_adapter", _default_action_adapter),
    )
    action_events = db.scalars(
        select(OutboxEvent).where(OutboxEvent.grievance_id == grievance.id)
    ).all()
    action_latency_ms = max(
        0, round((time.perf_counter() - action_started_at) * 1000)
    )
    write_ai_audit(
        db,
        "INTAKE_CONFIRMED",
        draft.confidence,
        result["matched_rules"],
        reference_no=reference_no,
    )
    db.commit()

    intake_trace_state = db.get(IntakeTraceState, draft.id)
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
        "ACTION_SKIPPED"
        if not action_events
        else "ACTION_FAILED"
        if action_failed
        else "ACTION_COMPLETED"
    )
    trace_stages = [
        ("Intake", intake_metadata),
        ("Case Memory", {
            "status": duplicate.status,
            "duplicate_status": duplicate.status,
            "matching_mode": (
                "E5_EMBEDDING"
                if embedder is not None
                else "LEXICAL_FALLBACK"
                if embedding_error
                else None
            ),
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
            "status": "FAILED" if action_failed else "COMPLETED",
            "action_codes": [
                *(["CASE_ASSIGNED"] if assignment is not None else []),
                *(event.event_type for event in action_events),
            ],
            "event_statuses": [event.status for event in action_events],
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
    ]
    emit_grievance_trace(trace_stages, sensitive=grievance.sensitive)

    return {
        "reference_no": reference_no,
        "ticket_access_token": ticket_token,
        "status": grievance.status,
        "decision": result["decision"],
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
        db.commit()
        return {
            "reference_no": reference_no,
            "status": grievance.status,
            "citizen_decision": proposal.citizen_decision,
        }
    if grievance.status != "RESOLUTION_PROPOSED" or proposal.citizen_decision != "AWAITING":
        raise HTTPException(status_code=409, detail="The proposed resolution is no longer open.")
    reopened = reopen_for_dispute(db, grievance, "CITIZEN")
    if not reopened:
        raise HTTPException(status_code=409, detail="The dispute has already been processed.")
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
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
        if (
            grievance.sensitive
            and user.role not in _IDENTITY_ACCESS_ROLES
        ):
            summary = "Sensitive complaint; supervisor review required."
            summary_label = "Restricted"
        elif _identity_hidden_from_user(grievance, user):
            summary = "Identity-protected complaint; authorized review required."
            summary_label = "Identity Protected"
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
            "identity_hiding": grievance.identity_hiding is not False,
        })
    return cases


@app.get("/officer/cases/{reference_no}")
def officer_case_detail(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role not in {"supervisor", "senior_officer", "administrator"}:
        raise HTTPException(
            status_code=403,
            detail="Sensitive case details are restricted to supervisors.",
        )
    identity_protected = _identity_hidden_from_user(grievance, user)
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
        "original_text": None if identity_protected else grievance.original_text,
        "language": grievance.language,
        "category_id": grievance.category_id,
        "sensitive": grievance.sensitive,
        "identity_hiding": grievance.identity_hiding is not False,
        "location": None if identity_protected else grievance.location,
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
            "proposal_text": (
                None if identity_protected else proposal.proposal_text
            ),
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
                duplicate_match.reference_no
                if duplicate_match and not identity_protected else None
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
                "reasoning": (
                    "Identity-protected details are withheld."
                    if identity_protected else row.reasoning
                ),
                "timestamp": row.timestamp,
            }
            for row in audit_rows
        ],
        "outbox": [
            {
                "id": row.id,
                "event_type": row.event_type,
                "status": row.status,
                "attempts": row.attempts,
                "last_error": None if identity_protected else row.last_error,
                "sent_at": row.sent_at,
            }
            for row in outbox_rows
        ],
    }


@app.post("/officer/cases/{reference_no}/duplicate/group")
def group_duplicate_case(
    reference_no: str,
    request: DuplicateGroupRequest,
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role not in {"supervisor", "senior_officer", "administrator"}:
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


@app.get("/officer/cases/{reference_no}/memory")
def similar_historical_cases(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive:
        return {
            "matches": [],
            "message": "No similar case: sensitive complaints are excluded from case memory.",
        }
    if grievance.identity_hiding is not False:
        return {
            "matches": [],
            "message": "No similar case: identity-protected complaints are excluded from case memory.",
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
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
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer", "administrator")),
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
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    result = run_sla_monitor(db)
    result["sla_escalations"] = process_breached_alert_escalations(db, effective_now(db))
    result["effective_now"] = effective_now(db).isoformat()
    return result


@app.get("/officer/sla/alerts")
def sla_alert_queue(
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    alerts = db.scalars(
        select(SlaAlert).order_by(SlaAlert.created_at.desc(), SlaAlert.id.desc())
    ).all()
    rows = []
    for alert in alerts:
        grievance = db.get(Grievance, alert.grievance_id)
        if grievance is None or (grievance.sensitive and user.role not in {"supervisor", "senior_officer", "administrator"}):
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    alert = db.get(SlaAlert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="SLA alert not found.")
    grievance = db.get(Grievance, alert.grievance_id)
    if grievance.sensitive and user.role not in {"supervisor", "senior_officer", "administrator"}:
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    alert = db.get(SlaAlert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="SLA alert not found.")
    grievance = db.get(Grievance, alert.grievance_id)
    if grievance.sensitive and user.role not in {"supervisor", "senior_officer", "administrator"}:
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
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
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer", "administrator")),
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role not in {"supervisor", "senior_officer", "administrator"}:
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role not in {"supervisor", "senior_officer", "administrator"}:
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
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer", "administrator")),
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
        db, "POLICY_REEVALUATED", access.confidence, result["matched_rules"],
        reference_no=grievance.reference_no,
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role not in {"supervisor", "senior_officer", "administrator"}:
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
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role not in {"supervisor", "senior_officer", "administrator"}:
        raise HTTPException(status_code=403, detail="Sensitive cases require supervisor handling.")
    proposal = db.get(ResolutionProposal, grievance.id)
    if proposal is None or proposal.citizen_decision != "CONFIRMED":
        raise HTTPException(
            status_code=409,
            detail="Explicit citizen confirmation is required before closing.",
        )
    incomplete_tasks = db.scalar(
        select(DepartmentTask.id)
        .where(
            DepartmentTask.grievance_id == grievance.id,
            DepartmentTask.status != "COMPLETED",
        )
        .limit(1)
    )
    if incomplete_tasks is not None:
        raise HTTPException(
            status_code=409,
            detail="All linked department tasks must be completed before the grievance can close.",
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
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer", "administrator")),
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


@app.get("/admin/policies/active")
def get_active_policy(
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    policy = active_policy(db)
    return {
        "active": policy is not None,
        "version": policy.version if policy else None,
        "payload": policy.payload if policy else {},
        "activated_at": policy.activated_at if policy else None,
        "activated_by": policy.activated_by if policy else None,
    }


@app.post("/admin/policies/activate")
def activate_live_policy(
    request: PolicyActivateRequest,
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    policy, message = activate_policy(db, request.payload, user.username)
    if policy is None:
        raise HTTPException(status_code=422, detail=message)
    return {
        "status": "ACTIVATED" if policy is not None else "REJECTED",
        "version": policy.version,
        "message": message,
        "required_fields": required_fields_for_complaint(db),
    }


@app.get("/admin/policies/history")
def policy_history(
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    audits = db.scalars(
        select(PolicyAuditLog).order_by(PolicyAuditLog.timestamp.desc(), PolicyAuditLog.id.desc())
    ).all()
    policies = db.scalars(
        select(PolicyVersion).order_by(PolicyVersion.created_at.desc(), PolicyVersion.id.desc())
    ).all()
    return {
        "policies": [
            {
                "version": policy.version,
                "checksum": policy.checksum,
                "is_active": policy.is_active,
                "activated_at": policy.activated_at,
                "activated_by": policy.activated_by,
                "payload": policy.payload,
            }
            for policy in policies
        ],
        "audit": [
            {
                "version": row.version,
                "actor": row.actor,
                "action": row.action,
                "result": row.result,
                "reason": row.reason,
                "timestamp": row.timestamp,
            }
            for row in audits
        ],
    }


@app.get("/officer/security-events")
def security_event_queue(
    user: OfficerUser = Depends(require_roles("supervisor", "administrator")),
    db: Session = Depends(get_db),
):
    events = db.scalars(
        select(SecurityEvent).order_by(SecurityEvent.created_at.desc(), SecurityEvent.id.desc())
    ).all()
    return [
        {
            "id": event.id,
            "actor": event.actor,
            "reference_no": event.reference_no,
            "event_type": event.event_type,
            "reason": event.reason,
            "blocked": event.blocked,
            "details": event.details,
            "created_at": event.created_at,
        }
        for event in events
    ]


@app.get("/officer/cases/{reference_no}/tasks")
def linked_department_tasks(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive and user.role not in {"supervisor", "senior_officer"}:
        raise HTTPException(status_code=403, detail="Sensitive case task details require senior review.")
    identity_protected = _identity_hidden_from_user(grievance, user)
    refresh_task_readiness(db, grievance.id)
    db.commit()
    tasks = db.scalars(
        select(DepartmentTask)
        .where(DepartmentTask.grievance_id == grievance.id)
        .order_by(DepartmentTask.id)
    ).all()
    transfers = db.scalars(
        select(DepartmentTransfer)
        .where(DepartmentTransfer.task_id.in_([task.id for task in tasks]))
        .order_by(DepartmentTransfer.created_at, DepartmentTransfer.id)
    ).all() if tasks else []
    return {
        "tasks": [
            {
                "id": task.id,
                "department_id": task.department_id,
                "title": (
                    "Identity-protected department task"
                    if identity_protected else task.title
                ),
                "owner": task.owner,
                "status": task.status,
                "priority": task.priority,
                "due_at": task.due_at,
                "depends_on_task_id": task.depends_on_task_id,
                "completed_at": task.completed_at,
                "can_start": task.status == "READY",
            }
            for task in tasks
        ],
        "transfers": [
            {
                "id": transfer.id,
                "task_id": transfer.task_id,
                "from_department_id": transfer.from_department_id,
                "to_department_id": transfer.to_department_id,
                "transferred_by": transfer.transferred_by,
                "reason": (
                    "Transfer details are restricted."
                    if identity_protected else transfer.reason
                ),
                "progress_delta": transfer.progress_delta,
                "created_at": transfer.created_at,
            }
            for transfer in transfers
        ],
    }


@app.post("/officer/cases/{reference_no}/tasks")
def add_department_task(
    reference_no: str,
    request: DepartmentTaskRequest,
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer", "administrator")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    try:
        task = create_department_task(
            db,
            grievance,
            department_id=request.department_id,
            title=request.title,
            owner=request.owner,
            due_at=request.due_at,
            depends_on_task_id=request.depends_on_task_id,
            priority=request.priority,
        )
        db.commit()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"task_id": task.id, "status": task.status, "owner": task.owner}


@app.post("/officer/cases/{reference_no}/tasks/{task_id}/transfer")
def transfer_linked_department_task(
    reference_no: str,
    task_id: int,
    request: DepartmentTaskTransferRequest,
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    task = db.get(DepartmentTask, task_id)
    if task is None or task.grievance_id != grievance.id:
        raise HTTPException(status_code=404, detail="Department task not found.")
    _ensure_sensitive_case_access(grievance, user)
    try:
        transfer_department_task(
            db,
            task,
            to_department_id=request.to_department_id,
            transferred_by=user.username,
            reason=request.reason,
            progress_made=request.progress_made,
        )
        db.commit()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"task_id": task.id, "status": task.status, "owner": task.owner}


@app.post("/officer/cases/{reference_no}/tasks/{task_id}/complete")
def complete_department_task(
    reference_no: str,
    task_id: int,
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    task = db.get(DepartmentTask, task_id)
    if task is None or task.grievance_id != grievance.id:
        raise HTTPException(status_code=404, detail="Department task not found.")
    _ensure_sensitive_case_access(grievance, user)
    if task.status != "READY":
        raise HTTPException(status_code=409, detail="Task is waiting on dependencies or is already closed.")
    task.status = "COMPLETED"
    task.completed_at = datetime.now(timezone.utc)
    refresh_task_readiness(db, grievance.id)
    session = db
    session.add(AuditLog(
        actor=user.username,
        action="DEPARTMENT_TASK_COMPLETED",
        reference_no=grievance.reference_no,
        model="WORKFLOW",
        confidence=None,
        reasoning=f"Department task {task.id} completed.",
    ))
    db.commit()
    return {"task_id": task.id, "status": task.status}


@app.post("/officer/cases/{reference_no}/evidence")
def upload_repair_evidence(
    reference_no: str,
    request: EvidenceUploadRequest,
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    _ensure_sensitive_case_access(grievance, user)
    if _identity_hidden_from_user(grievance, user):
        raise HTTPException(
            status_code=403,
            detail="Evidence upload requires identity-authorized review.",
        )
    try:
        evidence = store_evidence(
            db,
            grievance_id=grievance.id,
            submitted_by=user.username,
            evidence_type=request.evidence_type,
            file_name=request.file_name,
            mime_type=request.mime_type,
            payload=request.payload,
            gps_lat=request.gps_lat,
            gps_lon=request.gps_lon,
            captured_at=request.captured_at,
        )
        db.commit()
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Evidence could not be stored: {type(error).__name__}") from error
    return {
        "evidence_id": evidence.id,
        "sha256": evidence.sha256,
        "perceptual_hash": evidence.perceptual_hash,
        "assessment": "AWAITING_COMPARISON",
    }


@app.post("/officer/cases/{reference_no}/evidence/compare")
def compare_repair_evidence(
    reference_no: str,
    request: EvidenceCompareRequest,
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    _ensure_sensitive_case_access(grievance, user)
    if _identity_hidden_from_user(grievance, user):
        raise HTTPException(
            status_code=403,
            detail="Evidence comparison requires identity-authorized review.",
        )
    try:
        comparison = compare_evidence(
            db,
            grievance_id=grievance.id,
            original_evidence_id=request.original_evidence_id,
            submitted_evidence_id=request.submitted_evidence_id,
        )
        db.commit()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "comparison_id": comparison.id,
        "assessment": comparison.assessment,
        "confidence": comparison.confidence,
        "matched_evidence": comparison.matched_signals,
        "suspicious_signals": comparison.suspicious_signals,
        "uncertain_information": comparison.uncertain_signals,
        "explanation": comparison.explanation,
    }


@app.get("/officer/cases/{reference_no}/evidence")
def evidence_history(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    _ensure_sensitive_case_access(grievance, user)
    if _identity_hidden_from_user(grievance, user):
        raise HTTPException(
            status_code=403,
            detail="Evidence details require identity-authorized review.",
        )
    evidence = db.scalars(
        select(RepairEvidence)
        .where(RepairEvidence.grievance_id == grievance.id)
        .order_by(RepairEvidence.created_at, RepairEvidence.id)
    ).all()
    comparisons = db.scalars(
        select(EvidenceComparison)
        .where(EvidenceComparison.grievance_id == grievance.id)
        .order_by(EvidenceComparison.created_at, EvidenceComparison.id)
    ).all()
    return {
        "evidence": [
            {
                "id": row.id,
                "submitted_by": row.submitted_by,
                "evidence_type": row.evidence_type,
                "file_name": row.file_name,
                "mime_type": row.mime_type,
                "sha256": row.sha256,
                "gps_lat": row.gps_lat,
                "gps_lon": row.gps_lon,
                "captured_at": row.captured_at,
                "created_at": row.created_at,
            }
            for row in evidence
        ],
        "comparisons": [
            {
                "id": row.id,
                "original_evidence_id": row.original_evidence_id,
                "submitted_evidence_id": row.submitted_evidence_id,
                "assessment": row.assessment,
                "confidence": row.confidence,
                "matched_evidence": row.matched_signals,
                "suspicious_signals": row.suspicious_signals,
                "uncertain_information": row.uncertain_signals,
                "explanation": row.explanation,
                "reviewed_by": row.reviewed_by,
                "reviewed_at": row.reviewed_at,
            }
            for row in comparisons
        ],
    }


@app.post("/officer/hotspots/analyze")
def refresh_hotspot_analysis(
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer")),
    db: Session = Depends(get_db),
):
    analyses = analyze_hotspots(db)
    return [
        {
            "id": row.id,
            "category_id": row.category_id,
            "location": row.location_label,
            "incident_count": row.incident_count,
            "supporting_case_ids": row.supporting_case_ids,
            "possible_root_causes": row.possible_root_causes,
            "confidence": row.confidence,
            "uncertainty": row.uncertainty,
            "recommendation": row.recommendation,
            "period_start": row.period_start,
            "period_end": row.period_end,
        }
        for row in analyses
    ]


@app.get("/officer/hotspots")
def hotspot_queue(
    user: OfficerUser = Depends(require_roles("officer", "supervisor", "senior_officer")),
    db: Session = Depends(get_db),
):
    analyses = db.scalars(
        select(HotspotAnalysis).order_by(HotspotAnalysis.confidence.desc(), HotspotAnalysis.created_at.desc())
    ).all()
    return [
        {
            "id": row.id,
            "category_id": row.category_id,
            "location": row.location_label,
            "incident_count": row.incident_count,
            "supporting_case_ids": row.supporting_case_ids,
            "possible_root_causes": row.possible_root_causes,
            "confidence": row.confidence,
            "uncertainty": row.uncertainty,
            "recommendation": row.recommendation,
            "period_start": row.period_start,
            "period_end": row.period_end,
        }
        for row in analyses
    ]


@app.post("/intake/pending-submissions")
def register_pending_submission(
    request: PendingSubmissionRequest,
    db: Session = Depends(get_db),
):
    existing = db.scalar(
        select(PendingSubmission).where(
            PendingSubmission.idempotency_key == request.idempotency_key
        )
    )
    if existing is not None:
        existing = _pending_submission_by_owner(
            db,
            request.idempotency_key,
            request.owner_token,
            citizen_id=request.citizen_id,
            pending=existing,
        )
        return {
            "idempotency_key": existing.idempotency_key,
            "status": existing.status,
            "reference_no": existing.reference_no,
            "already_registered": True,
        }
    payload = dict(request.payload)
    payload.pop("owner_token", None)
    payload[_PENDING_OWNER_HASH_FIELD] = hashlib.sha256(
        request.owner_token.encode("utf-8")
    ).hexdigest()
    pending = PendingSubmission(
        idempotency_key=request.idempotency_key,
        citizen_id=request.citizen_id,
        payload=payload,
        status="PENDING",
    )
    db.add(pending)
    db.commit()
    return {
        "idempotency_key": pending.idempotency_key,
        "status": pending.status,
        "reference_no": None,
        "already_registered": False,
    }


@app.post("/intake/pending-submissions/{idempotency_key}/retry")
def retry_pending_submission(
    idempotency_key: str,
    request: PendingSubmissionRetryRequest,
    db: Session = Depends(get_db),
):
    pending = _pending_submission_by_owner(
        db,
        idempotency_key,
        request.owner_token,
    )
    if pending.status == "SUBMITTED" and pending.reference_no:
        return {
            "idempotency_key": pending.idempotency_key,
            "status": pending.status,
            "reference_no": pending.reference_no,
            "already_submitted": True,
        }

    if pending.status == "PROCESSING":
        processing_started = _safe_time(pending.updated_at)
        if (
            processing_started is not None
            and datetime.now(timezone.utc) - processing_started < timedelta(minutes=5)
        ):
            raise HTTPException(
                status_code=409,
                detail="This complaint submission is already being processed.",
            )
        pending.status = "PENDING"
        db.commit()

    claimed = db.execute(
        update(PendingSubmission)
        .where(
            PendingSubmission.id == pending.id,
            PendingSubmission.status == "PENDING",
        )
        .values(
            status="PROCESSING",
            retry_count=PendingSubmission.retry_count + 1,
            updated_at=datetime.now(timezone.utc),
        )
    )
    if claimed.rowcount != 1:
        db.refresh(pending)
        if pending.status == "SUBMITTED" and pending.reference_no:
            return {
                "idempotency_key": pending.idempotency_key,
                "status": pending.status,
                "reference_no": pending.reference_no,
                "already_submitted": True,
            }
        raise HTTPException(status_code=409, detail="Submission retry is already in progress.")
    db.commit()
    db.refresh(pending)

    payload = dict(pending.payload)
    text = str(payload.get("text", "")).strip()
    language = payload.get("language")
    if not text:
        pending.status = "FAILED"
        pending.last_error = "Missing complaint text"
        db.commit()
        return {
            "idempotency_key": pending.idempotency_key,
            "status": pending.status,
            "reference_no": None,
            "already_submitted": False,
        }

    draft_id = payload.get("draft_id")
    draft = db.get(IntakeDraft, draft_id) if isinstance(draft_id, str) else None
    if draft is not None and draft.status == "CONFIRMED" and draft.ticket_id is not None:
        grievance = db.get(Grievance, draft.ticket_id)
        if grievance is None:
            raise HTTPException(status_code=409, detail="Confirmed draft has no grievance.")
        pending.status = "SUBMITTED"
        pending.grievance_id = grievance.id
        pending.reference_no = grievance.reference_no
        pending.last_error = None
        db.commit()
        return {
            "idempotency_key": pending.idempotency_key,
            "status": pending.status,
            "reference_no": pending.reference_no,
            "already_submitted": True,
        }

    access_token = secrets.token_urlsafe(32)
    if draft is None:
        draft = IntakeDraft(
            id=secrets.token_urlsafe(18),
            access_token_hash=hashlib.sha256(access_token.encode("utf-8")).hexdigest(),
            original_text=text,
            current_text=text,
            preferred_language=str(language or ""),
            conversation=[],
            questions_asked=[],
            safety_flags=[],
        )
        db.add(draft)
        payload["draft_id"] = draft.id
        pending.payload = payload
        db.flush()
    else:
        draft.access_token_hash = hashlib.sha256(access_token.encode("utf-8")).hexdigest()

    try:
        _run_intake(db, draft)
        db.commit()
        confirmed = confirm_intake_draft(
            draft.id,
            f"Bearer {access_token}",
            db,
        )
        grievance = db.scalar(
            select(Grievance).where(
                Grievance.reference_no == confirmed["reference_no"]
            )
        )
        pending.status = "SUBMITTED"
        pending.grievance_id = grievance.id if grievance else None
        pending.reference_no = confirmed["reference_no"]
        pending.last_error = None
        db.commit()
    except Exception:
        db.rollback()
        current = db.get(PendingSubmission, pending.id)
        if current is not None and current.status == "PROCESSING":
            current.status = "PENDING"
            db.commit()
        raise
    return {
        "idempotency_key": pending.idempotency_key,
        "status": pending.status,
        "reference_no": pending.reference_no,
        "already_submitted": False,
    }


@app.post("/officer/cases/{reference_no}/escalate")
def escalate_case_now(
    reference_no: str,
    reason: str = "Missed SLA deadline.",
    user: OfficerUser = Depends(require_roles("supervisor", "senior_officer")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    event = escalate_missed_sla(
        db,
        grievance,
        reason=reason,
        now=effective_now(db),
        stage=grievance.status,
    )
    db.commit()
    if event is None:
        raise HTTPException(status_code=409, detail="Case is not eligible for escalation.")
    return {
        "reference_no": grievance.reference_no,
        "from_authority": event.from_authority,
        "to_authority": event.to_authority,
        "deadline": event.deadline,
        "reason": event.reason,
        "status": event.status,
    }
