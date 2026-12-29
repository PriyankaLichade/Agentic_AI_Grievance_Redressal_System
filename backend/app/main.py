import asyncio
import hashlib
import hmac
import math
import os
import secrets
import time
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import inspect, select, text
from sqlalchemy.orm import Session, sessionmaker
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core import config
from app.core.citizen_auth import (
    DevelopmentOtpProvider,
    create_challenge,
    identifier_hash,
    load_otp_provider,
    session_for_token,
    validate_identifier,
    verify_challenge,
)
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
    login_is_locked,
    normalize_username,
    record_login_failure,
    revoke_login_session,
    seed_demo_users,
    user_for_token,
)
from app.core.rate_limit import enforce_rate_limit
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
    Base,
    CaseAssignment,
    Category,
    Department,
    DuplicateAssessment,
    Grievance,
    IntakeDraft,
    IntakeTraceState,
    LoginThrottle,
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


class RequestBodyLimitMiddleware:
    def __init__(self, app: ASGIApp, *, max_bytes: int = 65_536) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > self.max_bytes:
                response = b'{"detail":"Request body exceeds the 65536-byte limit."}'
                await send({
                    "type": "http.response.start",
                    "status": 413,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(response)).encode("ascii")),
                    ],
                })
                await send({"type": "http.response.body", "body": response})
                return
            if not message.get("more_body", False):
                break

        replayed = False

        async def replay_body() -> Message:
            nonlocal replayed
            if replayed:
                return {"type": "http.request", "body": b"", "more_body": False}
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay_body, send)


def _ensure_additive_columns(database_engine) -> None:
    additions = {
        "intake_drafts": {
            "citizen_identifier_hash": "VARCHAR",
        },
        "ticket_access": {
            "citizen_identifier_hash": "VARCHAR",
        },
    }
    inspector = inspect(database_engine)
    with database_engine.begin() as connection:
        for table_name, columns in additions.items():
            if not inspector.has_table(table_name):
                continue
            existing = {column["name"] for column in inspector.get_columns(table_name)}
            for name, sql_type in columns.items():
                if name not in existing:
                    connection.execute(text(
                        f"ALTER TABLE {table_name} ADD COLUMN {name} {sql_type}"
                    ))


@asynccontextmanager
async def lifespan(application: FastAPI):
    database_engine = getattr(application.state, "database_engine", engine)
    install_audit_append_only(database_engine)
    Base.metadata.create_all(database_engine)
    _ensure_additive_columns(database_engine)
    with Session(database_engine) as session:
        seed_demo_users(session)
    otp_provider = getattr(application.state, "citizen_otp_provider", None)
    if otp_provider is None:
        otp_provider = load_otp_provider()
        application.state.citizen_otp_provider = otp_provider
    if os.getenv("APP_ENV", "development").casefold() == "production":
        if isinstance(otp_provider, DevelopmentOtpProvider):
            raise ValueError("The development citizen OTP provider cannot run in production.")
        if len(os.getenv("CITIZEN_IDENTITY_PEPPER", "").strip()) < 32:
            raise ValueError(
                "CITIZEN_IDENTITY_PEPPER must contain at least 32 characters in production."
            )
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
app.add_middleware(RequestBodyLimitMiddleware, max_bytes=65_536)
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
        return run_sla_monitor(session)


class PolicyEvaluationRequest(BaseModel):
    category_id: str | None = Field(default=None, max_length=120)
    confidence: Any = None
    complaint_text: str = Field(min_length=1, max_length=10000)
    safety_flags: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("safety_flags")
    @classmethod
    def bound_safety_flags(cls, values: list[str]) -> list[str]:
        if any(len(value) > 80 for value in values):
            raise ValueError("Safety flags must be at most 80 characters.")
        return values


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


class CitizenOtpRequest(BaseModel):
    identifier: str = Field(min_length=3, max_length=254)
    purpose: str = Field(default="login", pattern="^(login|recovery)$")


class CitizenOtpVerifyRequest(BaseModel):
    identifier: str = Field(min_length=3, max_length=254)
    challenge_id: str = Field(min_length=20, max_length=80)
    code: str = Field(min_length=6, max_length=6, pattern="^[0-9]{6}$")
    purpose: str = Field(default="login", pattern="^(login|recovery)$")


def _database_engine():
    return getattr(app.state, "database_engine", engine)


def get_db():
    factory = SessionLocal if _database_engine() is engine else sessionmaker(_database_engine())
    with factory() as session:
        yield session


def _request_account(
    db: Session,
    authorization: str | None,
    client_ip: str,
) -> str:
    if authorization and authorization.startswith("Bearer "):
        token = authorization.removeprefix("Bearer ").strip()
        citizen = session_for_token(db, token) if token else None
        if citizen is not None:
            return citizen.identifier_hash
        return hashlib.sha256(token.encode("utf-8")).hexdigest()
    return f"anonymous:{client_ip}"


def _audit_auth_event(
    db: Session,
    action: str,
    *,
    actor: str,
    reason: str,
) -> None:
    db.add(AuditLog(
        actor=actor,
        action=action,
        reasoning=reason[:240],
        timestamp=datetime.now(timezone.utc),
    ))


def _authenticated_citizen(
    db: Session,
    authorization: str | None,
):
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization.removeprefix("Bearer ").strip()
    return session_for_token(db, token) if token else None


def _enforce_intake_rate(
    db: Session,
    request: Request,
    authorization: str | None,
    *,
    citizen_account: str | None = None,
) -> None:
    client_ip = request.client.host if request.client else "unknown"
    enforce_rate_limit(
        db,
        request,
        scope="intake",
        account=citizen_account or _request_account(db, authorization, client_ip),
        ip_limit=20,
        account_limit=30,
        window_seconds=60,
    )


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
    authorized = bool(
        draft is not None
        and token
        and hmac.compare_digest(
            draft.access_token_hash,
            hashlib.sha256(token.encode("utf-8")).hexdigest(),
        )
    )
    citizen = _authenticated_citizen(db, authorization)
    if (
        not authorized
        and draft is not None
        and citizen is not None
        and draft.citizen_identifier_hash is not None
    ):
        authorized = hmac.compare_digest(
            draft.citizen_identifier_hash,
            citizen.identifier_hash,
        )
    if draft is None or not authorized:
        raise HTTPException(status_code=404, detail="Draft not found.")
    return draft, token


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
    authorized = bool(
        grievance is not None
        and access is not None
        and token
        and hmac.compare_digest(
            access.access_token_hash,
            hashlib.sha256(token.encode("utf-8")).hexdigest(),
        )
    )
    citizen = _authenticated_citizen(db, authorization)
    if (
        not authorized
        and citizen is not None
        and access is not None
        and access.citizen_identifier_hash is not None
    ):
        authorized = hmac.compare_digest(
            access.citizen_identifier_hash,
            citizen.identifier_hash,
        )
    if (
        grievance is None
        or access is None
        or not authorized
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


def _run_intake(db: Session, draft: IntakeDraft) -> None:
    started_at = time.perf_counter()
    result = _agent().process(
        draft.current_text,
        _category_candidates(db),
        conversation=draft.conversation,
        preferred_language=draft.preferred_language or None,
        questions_asked=draft.questions_asked,
    )
    _apply_intake_result(draft, result)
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


@app.get("/health/live")
def health_live():
    return {"status": "live"}


@app.get("/health/ready")
def health_ready():
    try:
        with _database_engine().connect() as connection:
            connection.execute(select(1))
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="Database is unavailable.",
        ) from error
    return {"status": "ready", "database": "ok"}


@app.post("/citizen/auth/request-otp")
def citizen_request_otp(
    payload: CitizenOtpRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    try:
        identifier = validate_identifier(payload.identifier)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    enforce_rate_limit(
        db,
        http_request,
        scope="citizen-otp-request",
        account=identifier_hash(identifier),
        ip_limit=10,
        account_limit=3,
        window_seconds=300,
    )
    challenge, code = create_challenge(
        db,
        identifier=identifier,
        purpose=payload.purpose,
    )
    provider = getattr(app.state, "citizen_otp_provider", None) or load_otp_provider()
    provider.send_otp(identifier, code)
    _audit_auth_event(
        db,
        "CITIZEN_OTP_REQUESTED",
        actor="CITIZEN",
        reason="Citizen one-time code requested.",
    )
    result = {
        "challenge_id": challenge.id,
        "expires_in_seconds": 300,
        "message": "If this identifier can receive a code, one has been sent.",
    }
    if isinstance(provider, DevelopmentOtpProvider):
        result["development_code"] = code
        result["development_only"] = True
    db.commit()
    return result


@app.post("/citizen/auth/verify-otp")
def citizen_verify_otp(
    payload: CitizenOtpVerifyRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    try:
        identifier = validate_identifier(payload.identifier)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    enforce_rate_limit(
        db,
        http_request,
        scope="citizen-otp-verify",
        account=identifier_hash(identifier),
        ip_limit=20,
        account_limit=10,
        window_seconds=300,
    )
    verified = verify_challenge(
        db,
        challenge_id=payload.challenge_id,
        identifier=identifier,
        purpose=payload.purpose,
        code=payload.code,
    )
    if verified is None:
        _audit_auth_event(
            db,
            "CITIZEN_LOGIN_FAILED",
            actor="CITIZEN",
            reason="Citizen one-time code verification failed.",
        )
        db.commit()
        raise HTTPException(status_code=401, detail="Invalid or expired code.")
    login_session, access_token = verified
    _audit_auth_event(
        db,
        "CITIZEN_LOGIN_SUCCEEDED",
        actor="CITIZEN",
        reason="Citizen one-time code verified.",
    )
    db.commit()
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_at": login_session.expires_at,
    }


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
    http_request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    client_ip = http_request.client.host if http_request.client else "unknown"
    enforce_rate_limit(
        db,
        http_request,
        scope="policy-evaluation",
        account=_request_account(db, authorization, client_ip),
        ip_limit=30,
        account_limit=60,
        window_seconds=60,
    )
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
    http_request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    citizen = _authenticated_citizen(db, authorization)
    _enforce_intake_rate(
        db,
        http_request,
        authorization,
        citizen_account=citizen.identifier_hash if citizen else None,
    )
    if authorization and citizen is None:
        raise HTTPException(status_code=401, detail="Citizen session is invalid or expired.")
    access_token = secrets.token_urlsafe(32)
    draft = IntakeDraft(
        id=secrets.token_urlsafe(18),
        access_token_hash=hashlib.sha256(access_token.encode("utf-8")).hexdigest(),
        citizen_identifier_hash=citizen.identifier_hash if citizen else None,
        original_text=request.text,
        current_text=request.text,
        preferred_language=request.language or "",
        conversation=[],
        questions_asked=[],
        safety_flags=[],
    )
    db.add(draft)
    db.flush()
    _run_intake(db, draft)
    db.commit()
    return {"access_token": access_token, "draft": _draft_payload(draft)}


@app.post("/intake/drafts/{draft_id}/reply")
def reply_to_intake_draft(
    draft_id: str,
    request: DraftTextRequest,
    http_request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, _ = _draft_by_token(db, draft_id, authorization)
    _enforce_intake_rate(
        db, http_request, authorization,
        citizen_account=draft.citizen_identifier_hash,
    )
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
    http_request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, _ = _draft_by_token(db, draft_id, authorization)
    _enforce_intake_rate(
        db, http_request, authorization,
        citizen_account=draft.citizen_identifier_hash,
    )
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
    http_request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, draft_token = _draft_by_token(db, draft_id, authorization)
    _enforce_intake_rate(
        db, http_request, authorization,
        citizen_account=draft.citizen_identifier_hash,
    )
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
        citizen_identifier_hash=draft.citizen_identifier_hash,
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
        result["reason"],
        reference_no=reference_no,
        complaint_text=draft.current_text,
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
    http_request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    draft, _ = _draft_by_token(db, draft_id, authorization)
    _enforce_intake_rate(
        db, http_request, authorization,
        citizen_account=draft.citizen_identifier_hash,
    )
    if draft.status != "DRAFT":
        raise HTTPException(status_code=409, detail="Draft cannot be cancelled.")
    draft.status = "CANCELLED"
    db.commit()
    return {"draft_id": draft.id, "status": draft.status}


@app.get("/intake/tickets/{reference_no}/track")
def track_intake_ticket(
    reference_no: str,
    http_request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    _enforce_intake_rate(db, http_request, authorization)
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
    http_request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    _enforce_intake_rate(db, http_request, authorization)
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
    http_request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    _enforce_intake_rate(db, http_request, authorization)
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
def officer_login(
    payload: OfficerLoginRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    try:
        enforce_rate_limit(
            db,
            http_request,
            scope="officer-login",
            account=normalize_username(payload.username),
            ip_limit=20,
            account_limit=10,
            window_seconds=60,
        )
    except HTTPException as error:
        if error.status_code == 429:
            _audit_auth_event(
                db,
                "OFFICER_LOGIN_RATE_LIMITED",
                actor="OFFICER_LOGIN",
                reason="Officer login rate limit exceeded.",
            )
            db.commit()
        raise

    locked = login_is_locked(db, payload.username)
    user = None if locked else authenticate_user(db, payload.username, payload.password)
    if user is None:
        if not locked:
            record_login_failure(db, payload.username)
        _audit_auth_event(
            db,
            "OFFICER_LOGIN_FAILED",
            actor="OFFICER_LOGIN",
            reason="Officer login failed or account is temporarily locked.",
        )
        db.commit()
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    throttle_key = hashlib.sha256(
        normalize_username(payload.username).encode("utf-8")
    ).hexdigest()
    throttle = db.get(LoginThrottle, throttle_key)
    if throttle is not None:
        throttle.failed_attempts = 0
        throttle.locked_until = None
    token, expires_at = create_login_session(db, user)
    _audit_auth_event(
        db,
        "OFFICER_LOGIN_SUCCEEDED",
        actor=user.username,
        reason="Officer login succeeded.",
    )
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
        elif grievance.identity_hiding:
            summary = "Citizen identity is hidden for this complaint."
            summary_label = "Identity hidden"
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
    elif grievance.identity_hiding:
        write_action_audit(
            db,
            user.username,
            "IDENTITY_HIDDEN_CASE_VIEWED",
            grievance.reference_no,
            "Officer accessed a case with identity hiding enabled.",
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
        "original_text": (
            "Citizen identity and complaint details are hidden."
            if grievance.identity_hiding else grievance.original_text
        ),
        "language": grievance.language,
        "category_id": grievance.category_id,
        "sensitive": grievance.sensitive,
        "identity_hiding": grievance.identity_hiding,
        "location": None if grievance.identity_hiding else grievance.location,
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
                "Resolution text hidden because identity protection applies."
                if grievance.identity_hiding else proposal.proposal_text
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
                "reasoning": (
                    "Audit details hidden because identity protection applies."
                    if grievance.identity_hiding else row.reasoning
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


@app.get("/officer/cases/{reference_no}/memory")
def similar_historical_cases(
    reference_no: str,
    user: OfficerUser = Depends(require_roles("officer", "supervisor")),
    db: Session = Depends(get_db),
):
    grievance = _case_by_reference(db, reference_no)
    if grievance.sensitive or grievance.identity_hiding:
        message = (
            "No similar case: sensitive complaints are excluded from case memory."
            if grievance.sensitive
            else "No similar case: identity-protected complaints are excluded."
        )
        return {
            "matches": [],
            "message": message,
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
