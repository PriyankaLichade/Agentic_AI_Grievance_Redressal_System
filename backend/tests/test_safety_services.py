import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from app.core.audit import write_ai_audit
from app.core.grievance_service import close_grievance
from app.db.models import AuditLog, Base, Grievance, install_audit_append_only


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    install_audit_append_only(engine)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def make_grievance(session, *, sensitive):
    grievance = Grievance(
        reference_no=f"REF-{int(sensitive)}",
        original_text="Invented complaint",
        sensitive=sensitive,
        identity_hiding=sensitive,
    )
    session.add(grievance)
    session.flush()
    return grievance


def test_ai_audit_stores_only_stable_policy_codes_and_uses_utc_timestamp(db):
    entry = write_ai_audit(
        db,
        "POLICY_EVALUATED",
        0.91,
        ["SENSITIVE_MATTER", "CONFIDENCE_BELOW_THRESHOLD"],
    )

    assert entry.actor == "AI_SYSTEM"
    assert entry.model == "rules"
    assert entry.confidence == 0.91
    assert entry.timestamp.utcoffset().total_seconds() == 0
    assert entry.reasoning == (
        "POLICY_RULES:SENSITIVE_MATTER,CONFIDENCE_BELOW_THRESHOLD"
    )


def test_ai_audit_rejects_free_form_reasoning(db):
    with pytest.raises(ValueError, match="stable policy rule codes"):
        write_ai_audit(
            db,
            "POLICY_EVALUATED",
            0.91,
            ["My name is Priya Sharma at 42 Cedar Road"],
        )

    assert db.scalar(select(AuditLog)) is None


def test_sqlite_audit_entries_cannot_be_updated_or_deleted(db):
    entry = write_ai_audit(db, "POLICY_EVALUATED", 0.9, ["SAFETY_SIGNAL"])
    db.commit()

    with pytest.raises(DBAPIError, match="append-only"):
        db.execute(
            text("UPDATE audit_logs SET action = 'CHANGED' WHERE id = :id"),
            {"id": entry.id},
        )
    db.rollback()
    with pytest.raises(DBAPIError, match="append-only"):
        db.execute(text("DELETE FROM audit_logs WHERE id = :id"), {"id": entry.id})


def test_sqlite_audit_entries_cannot_be_replaced(db):
    entry = write_ai_audit(db, "POLICY_EVALUATED", 0.9, ["SAFETY_SIGNAL"])
    db.commit()

    with pytest.raises(DBAPIError, match="append-only"):
        db.execute(
            text("INSERT OR REPLACE INTO audit_logs (id, actor, action) "
                 "VALUES (:id, 'OTHER', 'CHANGED')"),
            {"id": entry.id},
        )


def test_append_only_triggers_are_installed_for_an_existing_sqlite_table(tmp_path):
    database = tmp_path / "existing.sqlite"
    initial_engine = create_engine(f"sqlite:///{database}")
    with initial_engine.begin() as connection:
        connection.execute(text("CREATE TABLE audit_logs (id INTEGER PRIMARY KEY, action TEXT)"))
        connection.execute(text("INSERT INTO audit_logs (action) VALUES ('ORIGINAL')"))
    initial_engine.dispose()

    existing_engine = create_engine(f"sqlite:///{database}")
    install_audit_append_only(existing_engine)
    with pytest.raises(DBAPIError, match="append-only"):
        with existing_engine.begin() as connection:
            connection.execute(text("UPDATE audit_logs SET action = 'CHANGED'"))
    existing_engine.dispose()


def test_ai_cannot_close_sensitive_grievance_and_sensitive_flag_is_unchanged(db):
    grievance = make_grievance(db, sensitive=True)

    with pytest.raises(PermissionError, match="sensitive"):
        close_grievance(db, grievance, "AI_SYSTEM", confirmed_by="CITIZEN")

    assert grievance.status == "AWAITING_CONFIRMATION"
    assert grievance.sensitive is True


def test_ai_closure_requires_confirmation_even_for_non_sensitive_grievance(db):
    grievance = make_grievance(db, sensitive=False)

    with pytest.raises(PermissionError, match="confirmation"):
        close_grievance(db, grievance, "AI_SYSTEM")

    assert grievance.status == "AWAITING_CONFIRMATION"


def test_ai_can_close_non_sensitive_grievance_after_confirmation(db):
    grievance = make_grievance(db, sensitive=False)

    close_grievance(db, grievance, "AI_SYSTEM", confirmed_by="CITIZEN")

    assert grievance.status == "CLOSED"
    assert grievance.closed_by == "AI_SYSTEM"
    assert grievance.sensitive is False


def test_human_can_close_sensitive_grievance_without_lowering_flag(db):
    grievance = make_grievance(db, sensitive=True)

    close_grievance(db, grievance, "HUMAN_OFFICER")

    assert grievance.status == "CLOSED"
    assert grievance.closed_by == "HUMAN_OFFICER"
    assert grievance.sensitive is True
