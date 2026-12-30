"""Database tables. Category IDs and names are data, never hard-coded."""
from datetime import date, datetime, timezone

from sqlalchemy import (JSON, Boolean, CheckConstraint, DDL, Date, DateTime, Float,
                        ForeignKey, Integer, String, Text, UniqueConstraint, event)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

STATUSES = ("AWAITING_CONFIRMATION", "SUBMITTED", "ASSIGNED", "IN_PROGRESS",
            "RESOLUTION_PROPOSED", "CLOSED", "REOPENED")


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class CitizenUser(Base):
    __tablename__ = "citizen_users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(120), default="")
    password_hash: Mapped[str] = mapped_column(String)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class CitizenLoginSession(Base):
    __tablename__ = "citizen_login_sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("citizen_users.id"), index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Department(Base):
    __tablename__ = "departments"
    department_id: Mapped[str] = mapped_column(String, primary_key=True)
    department_name: Mapped[str] = mapped_column(String)
    data: Mapped[dict] = mapped_column(JSON)  # all other CSV columns


class Category(Base):
    __tablename__ = "categories"
    category_id: Mapped[str] = mapped_column(String, primary_key=True)
    category: Mapped[str] = mapped_column(String)
    subcategory: Mapped[str] = mapped_column(String)
    department_id: Mapped[str] = mapped_column(ForeignKey("departments.department_id"))
    default_assignee: Mapped[str] = mapped_column(String)
    sla_days: Mapped[int] = mapped_column(Integer)
    sensitive: Mapped[bool] = mapped_column(Boolean)
    identity_hiding: Mapped[bool] = mapped_column(Boolean)
    default_priority: Mapped[str] = mapped_column(String)
    auto_resolution_allowed: Mapped[bool] = mapped_column(Boolean)
    policy_note: Mapped[str] = mapped_column(Text, default="")


class History(Base):
    __tablename__ = "history"
    grievance_id: Mapped[str] = mapped_column(String, primary_key=True)
    complaint_text: Mapped[str] = mapped_column(Text)
    category_id: Mapped[str] = mapped_column(String)
    taluka: Mapped[str] = mapped_column(String, default="")
    locality: Mapped[str] = mapped_column(String, default="")
    submission_date: Mapped[date] = mapped_column(Date)
    resolution_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String)
    sensitive: Mapped[bool] = mapped_column(Boolean)
    identity_hiding: Mapped[bool] = mapped_column(Boolean)
    data: Mapped[dict] = mapped_column(JSON)


class Incident(Base):
    __tablename__ = "incidents"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class CaseMemoryEmbedding(Base):
    __tablename__ = "case_memory_embeddings"
    __table_args__ = (
        UniqueConstraint("source_type", "source_id", name="uq_memory_source"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    source_type: Mapped[str] = mapped_column(String)
    source_id: Mapped[str] = mapped_column(String)
    category_id: Mapped[str] = mapped_column(String, index=True)
    masked_text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list] = mapped_column(JSON)
    resolution_text: Mapped[str] = mapped_column(Text, default="")
    days_taken: Mapped[int | None] = mapped_column(Integer, nullable=True)
    feedback: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class MemoryIndexState(Base):
    __tablename__ = "memory_index_state"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_name: Mapped[str] = mapped_column(String)
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class TextEmbeddingCache(Base):
    __tablename__ = "text_embedding_cache"
    __table_args__ = (
        UniqueConstraint(
            "model_name", "prefix", "text_hash", name="uq_text_embedding_cache"
        ),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    model_name: Mapped[str] = mapped_column(String)
    prefix: Mapped[str] = mapped_column(String)
    text_hash: Mapped[str] = mapped_column(String)
    embedding: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Grievance(Base):
    __tablename__ = "grievances"
    __table_args__ = (
        CheckConstraint(
            "NOT (sensitive AND status = 'CLOSED' "
            "AND COALESCE(closed_by, 'AI_SYSTEM') = 'AI_SYSTEM')",
            name="no_ai_close_sensitive"),
        CheckConstraint("status IN (%s)" % ",".join(f"'{s}'" for s in STATUSES),
                        name="valid_status"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    reference_no: Mapped[str] = mapped_column(String, unique=True)
    original_text: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String, default="")
    category_id: Mapped[str | None] = mapped_column(String, nullable=True)
    location: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String, default="AWAITING_CONFIRMATION")
    # Safe default: treated as sensitive until the policy step decides otherwise.
    sensitive: Mapped[bool] = mapped_column(Boolean, default=True)
    identity_hiding: Mapped[bool] = mapped_column(Boolean, default=True)
    incident_id: Mapped[int | None] = mapped_column(ForeignKey("incidents.id"), nullable=True)
    closed_by: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class IntakeDraft(Base):
    __tablename__ = "intake_drafts"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    access_token_hash: Mapped[str] = mapped_column(String)
    original_text: Mapped[str] = mapped_column(Text)
    current_text: Mapped[str] = mapped_column(Text)
    preferred_language: Mapped[str] = mapped_column(String, default="")
    language: Mapped[str] = mapped_column(String, default="")
    english_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    category_id: Mapped[str | None] = mapped_column(String, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    location: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    urgency: Mapped[str | None] = mapped_column(String, nullable=True)
    missing_details: Mapped[list] = mapped_column(JSON, default=list)
    candidate_issues: Mapped[list] = mapped_column(JSON, default=list)
    selected_issue_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    conversation: Mapped[list] = mapped_column(JSON, default=list)
    questions_asked: Mapped[list] = mapped_column(JSON, default=list)
    question: Mapped[str | None] = mapped_column(Text, nullable=True)
    safety_flags: Mapped[list] = mapped_column(JSON, default=list)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    llm_failed: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String, default="DRAFT")
    ticket_id: Mapped[int | None] = mapped_column(
        ForeignKey("grievances.id"), nullable=True, unique=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class CitizenDraftOwnership(Base):
    __tablename__ = "citizen_draft_ownership"
    draft_id: Mapped[str] = mapped_column(
        ForeignKey("intake_drafts.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("citizen_users.id", ondelete="CASCADE"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class CitizenComplaintOwnership(Base):
    __tablename__ = "citizen_complaint_ownership"
    grievance_id: Mapped[int] = mapped_column(
        ForeignKey("grievances.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("citizen_users.id", ondelete="CASCADE"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class IntakeTraceState(Base):
    __tablename__ = "intake_trace_state"
    draft_id: Mapped[str] = mapped_column(
        ForeignKey("intake_drafts.id", ondelete="CASCADE"), primary_key=True
    )
    safe_metadata: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class TicketAccess(Base):
    __tablename__ = "ticket_access"
    ticket_id: Mapped[int] = mapped_column(ForeignKey("grievances.id"), primary_key=True)
    access_token_hash: Mapped[str] = mapped_column(String)
    english_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    urgency: Mapped[str | None] = mapped_column(String, nullable=True)
    location_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    policy_decision: Mapped[str] = mapped_column(String)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    llm_failed: Mapped[bool] = mapped_column(Boolean, default=False)
    safety_flags: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class OfficerUser(Base):
    __tablename__ = "officer_users"
    __table_args__ = (
        CheckConstraint("role IN ('officer', 'supervisor')", name="valid_officer_role"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String, unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String)
    role: Mapped[str] = mapped_column(String)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class OfficerLoginSession(Base):
    __tablename__ = "officer_login_sessions"
    token_hash: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("officer_users.id"))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class CaseAssignment(Base):
    __tablename__ = "case_assignments"
    grievance_id: Mapped[int] = mapped_column(
        ForeignKey("grievances.id"), primary_key=True
    )
    department_id: Mapped[str | None] = mapped_column(
        ForeignKey("departments.department_id"), nullable=True
    )
    assignee: Mapped[str | None] = mapped_column(String, nullable=True)
    priority: Mapped[str] = mapped_column(String, default="NORMAL")
    sentiment: Mapped[str] = mapped_column(String, default="unknown")
    policy_reason: Mapped[str] = mapped_column(Text, default="")
    sla_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revision: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class ActionApproval(Base):
    __tablename__ = "action_approvals"
    __table_args__ = (
        CheckConstraint(
            "status IN ('PENDING', 'APPROVED', 'REJECTED')",
            name="valid_action_approval_status",
        ),
    )
    grievance_id: Mapped[int] = mapped_column(
        ForeignKey("grievances.id"), primary_key=True
    )
    status: Mapped[str] = mapped_column(String, default="PENDING", index=True)
    reason: Mapped[str] = mapped_column(Text, default="")
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    decided_by: Mapped[str | None] = mapped_column(String, nullable=True)
    decision_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class ResolutionProposal(Base):
    __tablename__ = "resolution_proposals"
    grievance_id: Mapped[int] = mapped_column(
        ForeignKey("grievances.id"), primary_key=True
    )
    proposal_text: Mapped[str] = mapped_column(Text)
    proposed_by: Mapped[str] = mapped_column(String)
    proposed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    citizen_decision: Mapped[str] = mapped_column(String, default="AWAITING")
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revision: Mapped[int] = mapped_column(Integer, default=1)


class OutboxEvent(Base):
    __tablename__ = "outbox_events"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_outbox_idempotency_key"),
        CheckConstraint(
            "status IN ('PENDING', 'SENT', 'FAILED')", name="valid_outbox_status"
        ),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    grievance_id: Mapped[int] = mapped_column(ForeignKey("grievances.id"), index=True)
    event_type: Mapped[str] = mapped_column(String)
    idempotency_key: Mapped[str] = mapped_column(String)
    payload: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String, default="PENDING")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DuplicateAssessment(Base):
    __tablename__ = "duplicate_assessments"
    grievance_id: Mapped[int] = mapped_column(
        ForeignKey("grievances.id"), primary_key=True
    )
    incident_id: Mapped[int] = mapped_column(ForeignKey("incidents.id"))
    matched_grievance_id: Mapped[int | None] = mapped_column(
        ForeignKey("grievances.id"), nullable=True
    )
    status: Mapped[str] = mapped_column(String)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    meaning_score: Mapped[float] = mapped_column(Float, default=0.0)
    location_score: Mapped[float] = mapped_column(Float, default=0.0)
    time_score: Mapped[float] = mapped_column(Float, default=0.0)
    location_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    reason: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class SlaAlert(Base):
    __tablename__ = "sla_alerts"
    __table_args__ = (
        UniqueConstraint("grievance_id", "stage", name="uq_sla_case_stage"),
        CheckConstraint(
            "risk_state IN ('AT_RISK', 'BREACHED')",
            name="valid_sla_risk_state",
        ),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    grievance_id: Mapped[int] = mapped_column(ForeignKey("grievances.id"), index=True)
    stage: Mapped[str] = mapped_column(String)
    risk_state: Mapped[str] = mapped_column(String)
    risk_level: Mapped[str] = mapped_column(String, default="Medium")
    breach_risk_score: Mapped[float] = mapped_column(Float, default=0.0)
    prediction_reasons: Mapped[list] = mapped_column(JSON, default=list)
    recommended_action: Mapped[str] = mapped_column(Text, default="")
    configured_sla_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    remaining_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    estimated_resolution_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    prediction_timestamp: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    alert_status: Mapped[str] = mapped_column(String, default="ACTIVE")
    cooldown_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_alert_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    elapsed_days: Mapped[float] = mapped_column(Float)
    expected_days: Mapped[float] = mapped_column(Float)
    historical_sample_size: Mapped[int] = mapped_column(Integer, default=0)
    officer_load: Mapped[int] = mapped_column(Integer, default=0)
    acknowledged_by: Mapped[str | None] = mapped_column(String, nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    escalated_by: Mapped[str | None] = mapped_column(String, nullable=True)
    escalated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class PredictionAssessment(Base):
    __tablename__ = "prediction_assessments"
    id: Mapped[int] = mapped_column(primary_key=True)
    grievance_id: Mapped[int] = mapped_column(
        ForeignKey("grievances.id"), index=True
    )
    reference_no: Mapped[str] = mapped_column(String)
    risk_state: Mapped[str] = mapped_column(String)
    risk_level: Mapped[str] = mapped_column(String)
    breach_risk_score: Mapped[float] = mapped_column(Float)
    prediction_method: Mapped[str] = mapped_column(String)
    baseline_source: Mapped[str] = mapped_column(String)
    configured_sla_duration: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    elapsed_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    remaining_sla_duration: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    estimated_resolution_duration: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    expected_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    historical_sample_size: Mapped[int] = mapped_column(Integer)
    officer_load: Mapped[int] = mapped_column(Integer)
    data_sufficiency: Mapped[str] = mapped_column(String)
    prediction_reasons: Mapped[list] = mapped_column(JSON, default=list)
    recommended_action: Mapped[str] = mapped_column(Text)
    explanation: Mapped[str] = mapped_column(Text)
    limitations: Mapped[list] = mapped_column(JSON, default=list)
    prediction_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True)
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now
    )


class SlaTestClock(Base):
    __tablename__ = "sla_test_clock"
    id: Mapped[int] = mapped_column(primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    frozen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_by: Mapped[str | None] = mapped_column(String, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class RecurrenceSignal(Base):
    __tablename__ = "recurrence_signals"
    __table_args__ = (
        UniqueConstraint("signal_key", name="uq_recurrence_signal_key"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    signal_key: Mapped[str] = mapped_column(String)
    category_id: Mapped[str] = mapped_column(String)
    location_label: Mapped[str] = mapped_column(String)
    period_start: Mapped[date] = mapped_column(Date)
    period_end: Mapped[date] = mapped_column(Date)
    case_count: Mapped[int] = mapped_column(Integer, default=0)
    incident_count: Mapped[int] = mapped_column(Integer, default=0)
    recurrence_type: Mapped[str] = mapped_column(String, default="UNKNOWN")
    related_grievance_ids: Mapped[list] = mapped_column(JSON, default=list)
    recurrence_risk_level: Mapped[str] = mapped_column(String, default="Medium")
    supporting_reasons: Mapped[list] = mapped_column(JSON, default=list)
    acknowledged_by: Mapped[str | None] = mapped_column(String, nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    actor: Mapped[str] = mapped_column(String)
    action: Mapped[str] = mapped_column(String)
    reference_no: Mapped[str | None] = mapped_column(String, nullable=True)
    model: Mapped[str | None] = mapped_column(String, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    reasoning: Mapped[str] = mapped_column(Text, default="")
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


# Audit log is append-only on PostgreSQL.
event.listen(AuditLog.__table__, "after_create", DDL("""
CREATE OR REPLACE FUNCTION block_audit_change() RETURNS trigger AS $$
BEGIN RAISE EXCEPTION 'audit_logs is append-only'; END; $$ LANGUAGE plpgsql;
""").execute_if(dialect="postgresql"))
event.listen(AuditLog.__table__, "after_create", DDL("""
CREATE TRIGGER audit_append_only BEFORE UPDATE OR DELETE ON audit_logs
FOR EACH ROW EXECUTE FUNCTION block_audit_change();
""").execute_if(dialect="postgresql"))
event.listen(AuditLog.__table__, "after_create", DDL("""
CREATE TRIGGER IF NOT EXISTS audit_logs_no_update BEFORE UPDATE ON audit_logs
BEGIN SELECT RAISE(ABORT, 'audit_logs is append-only'); END;
""").execute_if(dialect="sqlite"))
event.listen(AuditLog.__table__, "after_create", DDL("""
CREATE TRIGGER IF NOT EXISTS audit_logs_no_delete BEFORE DELETE ON audit_logs
BEGIN SELECT RAISE(ABORT, 'audit_logs is append-only'); END;
""").execute_if(dialect="sqlite"))
event.listen(AuditLog.__table__, "after_create", DDL("""
CREATE TRIGGER IF NOT EXISTS audit_logs_no_replace BEFORE INSERT ON audit_logs
WHEN EXISTS (SELECT 1 FROM audit_logs WHERE id = NEW.id)
BEGIN SELECT RAISE(ABORT, 'audit_logs is append-only'); END;
""").execute_if(dialect="sqlite"))


def _ensure_sqlite_audit_triggers(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    try:
        exists = cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'audit_logs'"
        ).fetchone()
        if exists:
            cursor.execute("""
                CREATE TRIGGER IF NOT EXISTS audit_logs_no_update
                BEFORE UPDATE ON audit_logs
                BEGIN SELECT RAISE(ABORT, 'audit_logs is append-only'); END
            """)
            cursor.execute("""
                CREATE TRIGGER IF NOT EXISTS audit_logs_no_delete
                BEFORE DELETE ON audit_logs
                BEGIN SELECT RAISE(ABORT, 'audit_logs is append-only'); END
            """)
            cursor.execute("""
                CREATE TRIGGER IF NOT EXISTS audit_logs_no_replace
                BEFORE INSERT ON audit_logs
                WHEN EXISTS (SELECT 1 FROM audit_logs WHERE id = NEW.id)
                BEGIN SELECT RAISE(ABORT, 'audit_logs is append-only'); END
            """)
    finally:
        cursor.close()


def install_audit_append_only(engine) -> None:
    """Protect existing SQLite audit tables when their next connection is opened."""
    if engine.dialect.name == "sqlite" and not event.contains(
        engine, "connect", _ensure_sqlite_audit_triggers
    ):
        event.listen(engine, "connect", _ensure_sqlite_audit_triggers)
