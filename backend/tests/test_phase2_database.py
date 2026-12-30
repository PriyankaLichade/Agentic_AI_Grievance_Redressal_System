from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from app.db.models import (
    ActionExecution,
    AssignmentHistory,
    AuditLog,
    Base,
    CaseAssignment,
    Department,
    EmailNotification,
    Grievance,
    OfficerProfile,
    OfficerUser,
    OutboxEvent,
    WhatsAppNotification,
    WebhookExecution,
)
from app.db.schema_upgrade import ensure_phase2_schema, verify_phase2_schema


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def make_department(session, department_id="DEPT-WATER"):
    department = Department(
        department_id=department_id,
        department_name="Invented Water Department",
        data={},
    )
    session.add(department)
    session.flush()
    return department


def make_grievance(session, reference_no="GRV-PHASE2"):
    grievance = Grievance(
        reference_no=reference_no,
        original_text="Invented complaint",
        status="SUBMITTED",
        sensitive=False,
        identity_hiding=False,
    )
    session.add(grievance)
    session.flush()
    return grievance


def test_phase2_models_create_relationships_and_preserve_existing_models(db):
    department = make_department(db)
    grievance = make_grievance(db)
    officer_user = OfficerUser(
        username="invented-officer",
        password_hash="invented",
        role="officer",
        is_active=True,
    )
    db.add(officer_user)
    db.flush()
    officer = OfficerProfile(
        officer_user_id=officer_user.id,
        username="invented-officer",
        display_name="Invented Officer",
        department_id=department.department_id,
        is_available=True,
        is_active=True,
        is_mock=True,
    )
    db.add(officer)
    db.flush()
    action = ActionExecution(
        action_id="ACT-001",
        grievance_id=grievance.id,
        action_type="ASSIGN_DEPARTMENT",
        actor="AI_SYSTEM",
        idempotency_key="action:GRV-PHASE2:assign",
        execution_status="SUCCESS",
        result={"department_id": department.department_id},
        started_at=datetime.now(timezone.utc),
        completed_at=datetime.now(timezone.utc),
    )
    assignment = AssignmentHistory(
        grievance_id=grievance.id,
        department_id=department.department_id,
        officer_profile_id=officer.id,
        officer_username=officer.username,
        assigned_by="AI_SYSTEM",
        assignment_type="AUTO",
        priority="HIGH",
        revision=1,
        reason="Category policy routed the grievance.",
    )
    email = EmailNotification(
        grievance_id=grievance.id,
        recipient="citizen@example.test",
        subject="Grievance submitted",
        message="Your grievance was submitted.",
        provider="MOCK",
        delivery_status="SENT",
        idempotency_key="email:GRV-PHASE2:submitted",
        sent_at=datetime.now(timezone.utc),
    )
    whatsapp = WhatsAppNotification(
        grievance_id=grievance.id,
        recipient="+919876543210",
        message="Your grievance was submitted.",
        provider="MOCK",
        delivery_status="SENT",
        idempotency_key="whatsapp:GRV-PHASE2:submitted",
        sent_at=datetime.now(timezone.utc),
    )
    webhook = WebhookExecution(
        grievance_id=grievance.id,
        action_execution_id=action.action_id,
        provider="MOCK",
        event_type="GRIEVANCE_SUBMITTED",
        target_url_host="mock.local",
        request_payload={"reference_no": grievance.reference_no},
        response_status=200,
        execution_status="SUCCESS",
        execution_result={"mode": "mock"},
        attempts=1,
        idempotency_key="webhook:GRV-PHASE2:submitted",
        completed_at=datetime.now(timezone.utc),
    )
    db.add_all([action, assignment, email, whatsapp, webhook])
    db.commit()

    assert action.grievance is grievance
    assert grievance.action_executions == [action]
    assert assignment.grievance is grievance
    assert assignment.department is department
    assert assignment.officer_profile is officer
    assert officer.assignment_history == [assignment]
    assert officer.department is department
    assert officer.officer_user is officer_user
    assert email.grievance is grievance
    assert whatsapp.grievance is grievance
    assert webhook.grievance is grievance
    assert webhook.action_execution is action
    assert action.webhook_executions == [webhook]
    assert grievance.email_notifications == [email]
    assert grievance.whatsapp_notifications == [whatsapp]
    assert grievance.webhook_executions == [webhook]

    db.add(CaseAssignment(
        grievance_id=grievance.id,
        department_id=department.department_id,
        assignee="invented-officer",
        priority="NORMAL",
        revision=1,
    ))
    db.add(OutboxEvent(
        grievance_id=grievance.id,
        event_type="WORK_ORDER",
        idempotency_key="outbox:existing",
        payload={},
        status="PENDING",
    ))
    db.add(AuditLog(
        actor="AI_SYSTEM",
        action="EXISTING_AUDIT",
        reference_no=grievance.reference_no,
        reasoning="Existing model remains available.",
    ))
    db.commit()
    assert db.get(CaseAssignment, grievance.id) is not None
    assert db.scalar(select(OutboxEvent).where(
        OutboxEvent.idempotency_key == "outbox:existing"
    )) is not None
    assert db.scalar(select(AuditLog).where(
        AuditLog.action == "EXISTING_AUDIT"
    )) is not None


def test_unique_action_and_notification_keys_prevent_duplicates(db):
    department = make_department(db)
    grievance = make_grievance(db)
    db.add_all([
        ActionExecution(
            action_id="ACT-DUP",
            grievance_id=grievance.id,
            action_type="ASSIGN_DEPARTMENT",
            actor="AI_SYSTEM",
            idempotency_key="duplicate-action",
            execution_status="SUCCESS",
        ),
        EmailNotification(
            grievance_id=grievance.id,
            recipient="citizen@example.test",
            subject="Subject",
            message="Message",
            provider="MOCK",
            delivery_status="SENT",
            idempotency_key="duplicate-email",
        ),
        WhatsAppNotification(
            grievance_id=grievance.id,
            recipient="+919876543210",
            message="Message",
            provider="MOCK",
            delivery_status="SENT",
            idempotency_key="duplicate-whatsapp",
        ),
        WebhookExecution(
            grievance_id=grievance.id,
            provider="MOCK",
            event_type="TEST",
            execution_status="SUCCESS",
            idempotency_key="duplicate-webhook",
        ),
    ])
    db.commit()

    db.add(ActionExecution(
        action_id="ACT-DUP-2",
        grievance_id=grievance.id,
        action_type="ASSIGN_DEPARTMENT",
        actor="AI_SYSTEM",
        idempotency_key="duplicate-action",
        execution_status="SUCCESS",
    ))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()

    db.add(EmailNotification(
        grievance_id=grievance.id,
        recipient="citizen@example.test",
        subject="Subject",
        message="Message",
        provider="MOCK",
        delivery_status="SENT",
        idempotency_key="duplicate-email",
    ))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()

    db.add(WhatsAppNotification(
        grievance_id=grievance.id,
        recipient="+919876543210",
        message="Message",
        provider="MOCK",
        delivery_status="SENT",
        idempotency_key="duplicate-whatsapp",
    ))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()

    db.add(WebhookExecution(
        grievance_id=grievance.id,
        provider="MOCK",
        event_type="TEST",
        execution_status="SUCCESS",
        idempotency_key="duplicate-webhook",
    ))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()
    assert department.department_id == "DEPT-WATER"


def test_assignment_history_revision_and_officer_profile_uniqueness(db):
    department = make_department(db)
    grievance = make_grievance(db)
    user = OfficerUser(
        username="unique-officer",
        password_hash="invented",
        role="officer",
        is_active=True,
    )
    db.add(user)
    db.flush()
    officer = OfficerProfile(
        officer_user_id=user.id,
        username="unique-officer",
        display_name="Unique Officer",
        department_id=department.department_id,
    )
    db.add(officer)
    db.flush()
    db.add(AssignmentHistory(
        grievance_id=grievance.id,
        department_id=department.department_id,
        officer_profile_id=officer.id,
        officer_username=officer.username,
        assigned_by="AI_SYSTEM",
        assignment_type="AUTO",
        revision=1,
    ))
    db.commit()

    db.add(AssignmentHistory(
        grievance_id=grievance.id,
        department_id=department.department_id,
        officer_profile_id=officer.id,
        officer_username=officer.username,
        assigned_by="SUPERVISOR",
        assignment_type="MANUAL",
        revision=1,
    ))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()

    db.add(OfficerProfile(
        officer_user_id=user.id,
        username="second-profile",
        display_name="Second Profile",
        department_id=department.department_id,
    ))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_additive_migration_preserves_existing_grievance_and_creates_phase2_tables(tmp_path):
    database = tmp_path / "phase2.sqlite"
    engine = create_engine(f"sqlite:///{database}")
    Grievance.__table__.create(engine)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO grievances "
                "(reference_no, original_text, language, category_id, location, status, "
                "sensitive, identity_hiding, incident_id, closed_by, created_at) "
                "VALUES ('KEEP-PHASE2', 'Invented existing complaint', '', NULL, '{}', "
                "'SUBMITTED', 0, 0, NULL, NULL, '2026-01-01 00:00:00')"
            )
        )

    ensure_phase2_schema(engine)
    with Session(engine) as session:
        existing = session.scalar(
            select(Grievance).where(Grievance.reference_no == "KEEP-PHASE2")
        )
        assert existing is not None
        assert existing.original_text == "Invented existing complaint"
    assert verify_phase2_schema(engine) == {
        "action_executions": True,
        "assignment_history": True,
        "email_notifications": True,
        "officer_profiles": True,
        "webhook_executions": True,
        "whatsapp_notifications": True,
    }
    assert inspect(engine).has_table("action_executions")
    assert inspect(engine).has_table("assignment_history")
    assert inspect(engine).has_table("officer_profiles")
    assert inspect(engine).has_table("email_notifications")
    assert inspect(engine).has_table("whatsapp_notifications")
    assert inspect(engine).has_table("webhook_executions")
    engine.dispose()


def test_phase2_tables_compile_for_sqlite_and_postgresql():
    for table in (
        ActionExecution.__table__,
        AssignmentHistory.__table__,
        OfficerProfile.__table__,
        EmailNotification.__table__,
        WhatsAppNotification.__table__,
        WebhookExecution.__table__,
    ):
        sqlite_sql = str(CreateTable(table).compile(dialect=sqlite.dialect()))
        postgres_sql = str(CreateTable(table).compile(dialect=postgresql.dialect()))
        assert "CREATE TABLE" in sqlite_sql
        assert "CREATE TABLE" in postgres_sql
