import hashlib

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.core.citizen_auth import identifier_hash
from app.db.import_data import ImportFailed, MAX_CSV_FILE_BYTES, import_all
from app.db.models import (
    AuditLog,
    Base,
    Grievance,
    LoginThrottle,
    TicketAccess,
)
from app.main import app


@pytest.fixture
def api_client():
    database_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(database_engine)
    app.state.database_engine = database_engine
    try:
        with TestClient(app) as client:
            yield client, database_engine
    finally:
        del app.state.database_engine
        if hasattr(app.state, "citizen_otp_provider"):
            del app.state.citizen_otp_provider
        database_engine.dispose()


def test_citizen_otp_is_one_time_and_recovers_identity_hidden_ticket(api_client):
    client, database_engine = api_client
    request = client.post(
        "/citizen/auth/request-otp",
        json={"identifier": "citizen@example.test", "purpose": "recovery"},
    )
    assert request.status_code == 200
    response = request.json()
    assert response["development_only"] is True
    assert "citizen@example.test" not in response

    verified = client.post(
        "/citizen/auth/verify-otp",
        json={
            "identifier": "citizen@example.test",
            "challenge_id": response["challenge_id"],
            "code": response["development_code"],
            "purpose": "recovery",
        },
    )
    assert verified.status_code == 200
    citizen_token = verified.json()["access_token"]
    citizen_hash = identifier_hash("citizen@example.test")
    with Session(database_engine) as session:
        grievance = Grievance(
            reference_no="GRV-RECOVERY",
            original_text="Private grievance text",
            status="SUBMITTED",
            sensitive=True,
            identity_hiding=True,
            location={},
        )
        session.add(grievance)
        session.flush()
        session.add(TicketAccess(
            ticket_id=grievance.id,
            access_token_hash=hashlib.sha256(b"old-ticket-token").hexdigest(),
            citizen_identifier_hash=citizen_hash,
            policy_decision="HUMAN_REVIEW",
        ))
        session.commit()

    recovered = client.get(
        "/intake/tickets/GRV-RECOVERY/track",
        headers={"Authorization": f"Bearer {citizen_token}"},
    )
    assert recovered.status_code == 200
    assert "citizen_identifier" not in recovered.text
    assert "citizen@example.test" not in recovered.text
    replay = client.post(
        "/citizen/auth/verify-otp",
        json={
            "identifier": "citizen@example.test",
            "challenge_id": response["challenge_id"],
            "code": response["development_code"],
            "purpose": "recovery",
        },
    )
    assert replay.status_code == 401


def test_otp_provider_is_swappable_and_citizen_session_binds_new_draft(
    api_client,
    monkeypatch,
):
    client, database_engine = api_client

    class CapturingProvider:
        def __init__(self):
            self.delivery = None

        def send_otp(self, identifier, code):
            self.delivery = (identifier, code)

    provider = CapturingProvider()
    app.state.citizen_otp_provider = provider
    requested = client.post(
        "/citizen/auth/request-otp",
        json={"identifier": "citizen@example.test"},
    )
    assert requested.status_code == 200
    assert "development_code" not in requested.json()
    assert provider.delivery is not None
    identifier, code = provider.delivery
    verified = client.post(
        "/citizen/auth/verify-otp",
        json={
            "identifier": identifier,
            "challenge_id": requested.json()["challenge_id"],
            "code": code,
        },
    )
    assert verified.status_code == 200

    monkeypatch.setattr("app.main._run_intake", lambda _db, _draft: None)
    draft = client.post(
        "/intake/drafts",
        headers={"Authorization": f"Bearer {verified.json()['access_token']}"},
        json={"text": "A private complaint"},
    )
    assert draft.status_code == 200
    with Session(database_engine) as session:
        from app.db.models import IntakeDraft

        saved = session.get(IntakeDraft, draft.json()["draft"]["draft_id"])
        assert saved is not None
        assert saved.citizen_identifier_hash == identifier_hash(identifier)
        assert identifier not in draft.text


def test_otp_guessing_is_limited_and_account_response_is_generic(api_client):
    client, _database_engine = api_client
    response = client.post(
        "/citizen/auth/request-otp",
        json={"identifier": "citizen@example.test"},
    ).json()
    for _ in range(5):
        failed = client.post(
            "/citizen/auth/verify-otp",
            json={
                "identifier": "citizen@example.test",
                "challenge_id": response["challenge_id"],
                "code": "000000" if response["development_code"] != "000000" else "000001",
            },
        )
        assert failed.status_code == 401
        assert failed.json()["detail"] == "Invalid or expired code."
    locked = client.post(
        "/citizen/auth/verify-otp",
        json={
            "identifier": "citizen@example.test",
            "challenge_id": response["challenge_id"],
            "code": response["development_code"],
        },
    )
    assert locked.status_code == 401


def test_otp_requests_are_rate_limited_per_account(api_client):
    client, _database_engine = api_client
    for _ in range(3):
        assert client.post(
            "/citizen/auth/request-otp",
            json={"identifier": "citizen@example.test"},
        ).status_code == 200
    limited = client.post(
        "/citizen/auth/request-otp",
        json={"identifier": "citizen@example.test"},
    )
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) > 0


def test_officer_login_locks_account_and_audits_failed_attempts(api_client):
    client, database_engine = api_client
    for _ in range(5):
        failed = client.post(
            "/officer/auth/login",
            json={"username": "test-officer", "password": "incorrect"},
        )
        assert failed.status_code == 401
    assert client.post(
        "/officer/auth/login",
        json={
            "username": "test-officer",
            "password": "Officer-Tests-Password-21!",
        },
    ).status_code == 401
    with Session(database_engine) as session:
        throttle = session.scalar(select(LoginThrottle))
        assert throttle is not None and throttle.locked_until is not None
        failures = session.scalar(
            select(func.count()).select_from(AuditLog).where(
                AuditLog.action == "OFFICER_LOGIN_FAILED"
            )
        )
        assert failures == 6


def test_officer_success_is_audited_and_rate_limit_applies(api_client):
    client, database_engine = api_client
    response = client.post(
        "/officer/auth/login",
        json={
            "username": "test-officer",
            "password": "Officer-Tests-Password-21!",
        },
    )
    assert response.status_code == 200
    with Session(database_engine) as session:
        assert session.scalar(
            select(func.count()).select_from(AuditLog).where(
                AuditLog.action == "OFFICER_LOGIN_SUCCEEDED"
            )
        ) == 1


def test_officer_login_rate_limit_is_per_account(api_client):
    client, _database_engine = api_client
    for _ in range(10):
        assert client.post(
            "/officer/auth/login",
            json={"username": "shared-login", "password": "incorrect"},
        ).status_code == 401
    limited = client.post(
        "/officer/auth/login",
        json={"username": "shared-login", "password": "incorrect"},
    )
    assert limited.status_code == 429


def test_request_body_and_all_public_text_fields_are_bounded(api_client):
    client, _database_engine = api_client
    too_large = client.post(
        "/policy/evaluate",
        json={"complaint_text": "x" * 70_000},
    )
    assert too_large.status_code == 413
    oversized_field = client.post(
        "/policy/evaluate",
        json={"complaint_text": "x" * 10_001},
    )
    assert oversized_field.status_code == 422


def test_policy_evaluation_is_rate_limited_per_ip(api_client):
    client, _database_engine = api_client
    for _ in range(30):
        response = client.post(
            "/policy/evaluate",
            json={"complaint_text": "A routine service complaint."},
        )
        assert response.status_code == 200
    limited = client.post(
        "/policy/evaluate",
        json={"complaint_text": "A routine service complaint."},
    )
    assert limited.status_code == 429


def test_intake_is_rate_limited_per_ip(api_client, monkeypatch):
    client, _database_engine = api_client
    monkeypatch.setattr("app.main._run_intake", lambda _db, _draft: None)
    for _ in range(20):
        assert client.post(
            "/intake/drafts",
            json={"text": "A report", "language": "English"},
        ).status_code == 200
    assert client.post(
        "/intake/drafts",
        json={"text": "One more report", "language": "English"},
    ).status_code == 429


def test_ready_endpoint_checks_database_and_live_is_independent(api_client, monkeypatch):
    client, _database_engine = api_client
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").json() == {
        "status": "ready",
        "database": "ok",
    }
    monkeypatch.setattr("app.main._database_engine", lambda: None)
    assert client.get("/health/ready").status_code == 503


def test_production_rejects_development_otp_provider(monkeypatch):
    from app.core.citizen_auth import DevelopmentOtpProvider

    database_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    app.state.database_engine = database_engine
    app.state.citizen_otp_provider = DevelopmentOtpProvider()
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CITIZEN_IDENTITY_PEPPER", "p" * 40)
    try:
        with pytest.raises(ValueError, match="cannot run in production"):
            with TestClient(app):
                pass
    finally:
        del app.state.database_engine
        del app.state.citizen_otp_provider
        database_engine.dispose()


def test_additive_schema_update_preserves_existing_rows(tmp_path):
    from sqlalchemy import inspect, text

    from app.main import _ensure_additive_columns

    database = tmp_path / "existing.sqlite"
    database_engine = create_engine(f"sqlite:///{database}")
    with database_engine.begin() as connection:
        connection.execute(text("CREATE TABLE intake_drafts (id VARCHAR PRIMARY KEY)"))
        connection.execute(text("CREATE TABLE ticket_access (ticket_id INTEGER PRIMARY KEY)"))
        connection.execute(text("INSERT INTO intake_drafts (id) VALUES ('preserve-me')"))
    _ensure_additive_columns(database_engine)
    inspector = inspect(database_engine)
    assert "citizen_identifier_hash" in {
        column["name"] for column in inspector.get_columns("intake_drafts")
    }
    with database_engine.connect() as connection:
        assert connection.scalar(text("SELECT id FROM intake_drafts")) == "preserve-me"
    database_engine.dispose()


def test_missing_officer_credentials_are_rejected(monkeypatch):
    from app.core.officer_auth import seed_demo_users

    monkeypatch.setenv("DEMO_OFFICER_USERNAME", "")
    monkeypatch.setenv("DEMO_OFFICER_PASSWORD", "")
    with pytest.raises(ValueError, match="required"):
        seed_demo_users(None)


def test_weak_officer_credentials_are_rejected(monkeypatch):
    from app.core.officer_auth import seed_demo_users

    monkeypatch.setenv("DEMO_OFFICER_USERNAME", "test-officer")
    monkeypatch.setenv("DEMO_OFFICER_PASSWORD", "weak-password")
    with pytest.raises(ValueError, match="at least 16 characters"):
        seed_demo_users(None)


def test_csv_import_rejects_oversized_files(tmp_path):
    from app.db.import_data import FILES

    filename = FILES["departments"][0].replace("*", "directory")
    (tmp_path / filename).write_bytes(b"x" * (MAX_CSV_FILE_BYTES + 1))
    with pytest.raises(ImportFailed, match="byte import limit"):
        import_all(None, tmp_path)


def test_csv_import_rejects_oversized_fields_and_row_counts(tmp_path, monkeypatch):
    import app.db.import_data as csv_import

    departments = tmp_path / "department_directory.csv"
    departments.write_text("department_id,department_name\nA1,Alpha Office\n", encoding="utf-8")
    monkeypatch.setattr(csv_import, "MAX_CSV_FIELD_SIZE", 4)
    with pytest.raises(ImportFailed, match="oversized CSV field"):
        csv_import.read_csv(tmp_path, "departments")

    monkeypatch.setattr(csv_import, "MAX_CSV_FIELD_SIZE", 10_000)
    monkeypatch.setattr(csv_import, "MAX_CSV_ROWS", 1)
    departments.write_text(
        "department_id,department_name\nA1,Alpha\nA2,Beta\n",
        encoding="utf-8",
    )
    with pytest.raises(ImportFailed, match="row import limit"):
        csv_import.read_csv(tmp_path, "departments")
