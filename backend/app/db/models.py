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
        CheckConstraint(
            "role IN ('officer', 'supervisor', 'senior_officer', 'administrator')",
            name="valid_officer_role",
        ),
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
    acknowledged_by: Mapped[str | None] = mapped_column(String, nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class PolicyVersion(Base):
    __tablename__ = "policy_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[str] = mapped_column(String, unique=True)
    payload: Mapped[dict] = mapped_column(JSON)
    checksum: Mapped[str] = mapped_column(String)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    activated_by: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class PolicyAuditLog(Base):
    __tablename__ = "policy_audit_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[str] = mapped_column(String)
    actor: Mapped[str] = mapped_column(String)
    action: Mapped[str] = mapped_column(String)
    payload: Mapped[dict] = mapped_column(JSON)
    result: Mapped[str] = mapped_column(String)
    reason: Mapped[str] = mapped_column(Text, default="")
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class CasePolicySnapshot(Base):
    __tablename__ = "case_policy_snapshots"
    grievance_id: Mapped[int] = mapped_column(
        ForeignKey("grievances.id"), primary_key=True
    )
    policy_version: Mapped[str] = mapped_column(String)
    policy_payload: Mapped[dict] = mapped_column(JSON)
    required_fields: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class SecurityEvent(Base):
    __tablename__ = "security_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    actor: Mapped[str] = mapped_column(String, default="CITIZEN")
    reference_no: Mapped[str | None] = mapped_column(String, nullable=True)
    event_type: Mapped[str] = mapped_column(String)
    reason: Mapped[str] = mapped_column(Text)
    blocked: Mapped[bool] = mapped_column(Boolean, default=True)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class DepartmentTask(Base):
    __tablename__ = "department_tasks"
    id: Mapped[int] = mapped_column(primary_key=True)
    grievance_id: Mapped[int] = mapped_column(ForeignKey("grievances.id"), index=True)
    department_id: Mapped[str] = mapped_column(ForeignKey("departments.department_id"))
    title: Mapped[str] = mapped_column(String)
    owner: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String, default="WAITING")
    priority: Mapped[str] = mapped_column(String, default="NORMAL")
    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    depends_on_task_id: Mapped[int | None] = mapped_column(
        ForeignKey("department_tasks.id"), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class DepartmentTransfer(Base):
    __tablename__ = "department_transfers"
    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("department_tasks.id"), index=True)
    from_department_id: Mapped[str | None] = mapped_column(String, nullable=True)
    to_department_id: Mapped[str] = mapped_column(String)
    transferred_by: Mapped[str] = mapped_column(String)
    reason: Mapped[str] = mapped_column(Text)
    progress_delta: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class RepairEvidence(Base):
    __tablename__ = "repair_evidence"
    id: Mapped[int] = mapped_column(primary_key=True)
    grievance_id: Mapped[int] = mapped_column(ForeignKey("grievances.id"), index=True)
    submitted_by: Mapped[str] = mapped_column(String)
    evidence_type: Mapped[str] = mapped_column(String)
    file_name: Mapped[str] = mapped_column(String)
    mime_type: Mapped[str] = mapped_column(String)
    sha256: Mapped[str] = mapped_column(String)
    perceptual_hash: Mapped[str | None] = mapped_column(String, nullable=True)
    gps_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    gps_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    storage_ref: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class EvidenceComparison(Base):
    __tablename__ = "evidence_comparisons"
    id: Mapped[int] = mapped_column(primary_key=True)
    grievance_id: Mapped[int] = mapped_column(ForeignKey("grievances.id"), index=True)
    original_evidence_id: Mapped[int] = mapped_column(ForeignKey("repair_evidence.id"))
    submitted_evidence_id: Mapped[int] = mapped_column(ForeignKey("repair_evidence.id"))
    assessment: Mapped[str] = mapped_column(String)
    confidence: Mapped[float] = mapped_column(Float)
    matched_signals: Mapped[list] = mapped_column(JSON, default=list)
    suspicious_signals: Mapped[list] = mapped_column(JSON, default=list)
    uncertain_signals: Mapped[list] = mapped_column(JSON, default=list)
    explanation: Mapped[str] = mapped_column(Text)
    reviewed_by: Mapped[str | None] = mapped_column(String, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class PendingSubmission(Base):
    __tablename__ = "pending_submissions"
    id: Mapped[int] = mapped_column(primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String, unique=True, index=True)
    citizen_id: Mapped[str] = mapped_column(String)
    payload: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String, default="PENDING")
    grievance_id: Mapped[int | None] = mapped_column(
        ForeignKey("grievances.id"), nullable=True
    )
    reference_no: Mapped[str | None] = mapped_column(String, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now, onupdate=now
    )


class HotspotAnalysis(Base):
    __tablename__ = "hotspot_analyses"
    id: Mapped[int] = mapped_column(primary_key=True)
    category_id: Mapped[str] = mapped_column(String)
    location_label: Mapped[str] = mapped_column(String)
    incident_count: Mapped[int] = mapped_column(Integer)
    supporting_case_ids: Mapped[list] = mapped_column(JSON, default=list)
    possible_root_causes: Mapped[list] = mapped_column(JSON, default=list)
    confidence: Mapped[float] = mapped_column(Float)
    uncertainty: Mapped[str] = mapped_column(Text)
    recommendation: Mapped[str] = mapped_column(Text)
    period_start: Mapped[date] = mapped_column(Date)
    period_end: Mapped[date] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class EscalationEvent(Base):
    __tablename__ = "escalation_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    grievance_id: Mapped[int] = mapped_column(ForeignKey("grievances.id"), index=True)
    trigger_type: Mapped[str] = mapped_column(String)
    trigger_key: Mapped[str] = mapped_column(String, unique=True)
    from_authority: Mapped[str] = mapped_column(String)
    to_authority: Mapped[str] = mapped_column(String)
    reason: Mapped[str] = mapped_column(Text)
    deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    original_deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String, default="OPEN")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class CaseTimelineEvent(Base):
    __tablename__ = "case_timeline_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    grievance_id: Mapped[int] = mapped_column(ForeignKey("grievances.id"), index=True)
    event_type: Mapped[str] = mapped_column(String)
    actor: Mapped[str] = mapped_column(String)
    summary: Mapped[str] = mapped_column(Text)
    event_metadata: Mapped[dict] = mapped_column("metadata", JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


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
