from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.extensions import validate_policy_payload
from app.db.models import AuditLog, Base, Category, Department, Grievance
from app.main import app, get_db


def test_policy_payload_rejects_unknown_fields_and_boolean_sla_values():
    base_payload = {
        "version": "V2",
        "department_assignments": {
            "CAT-X": {"department_id": "DEPT-X", "sla_days": 3},
        },
    }

    valid, reason = validate_policy_payload({
        **base_payload,
        "citizen_note": "My name is Priya Sharma at 42 Cedar Road.",
    })
    assert valid is False
    assert reason == "Policy payload contains unsupported fields."

    valid, reason = validate_policy_payload({
        "version": "V2",
        "department_assignments": {
            "CAT-X": {"department_id": "DEPT-X", "sla_days": True},
        },
    })
    assert valid is False
    assert "positive integer" in reason


def test_policy_evaluate_is_a_dry_run_and_uses_database_category():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    app.state.database_engine = engine
    test_sessions = sessionmaker(engine)
    with test_sessions() as session:
        session.add(Department(
            department_id="DEPT-X",
            department_name="Invented Office",
            data={},
        ))
        session.add(Category(
            category_id="CAT-X",
            category="Invented Category",
            subcategory="Invented Subcategory",
            department_id="DEPT-X",
            default_assignee="Invented Officer",
            sla_days=3,
            sensitive=False,
            identity_hiding=False,
            default_priority="NORMAL",
            auto_resolution_allowed=True,
        ))
        session.commit()

    def override_get_db():
        with test_sessions() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            response = client.post(
                "/policy/evaluate",
                json={
                    "category_id": "CAT-X",
                    "confidence": 0.9,
                    "complaint_text": (
                        "Water outage near Ward 12 on Main Road. My name is "
                        "Priya Sharma; my home address is 42 Cedar Road. Call "
                        "9876543210, email help@example.org, Aadhaar 1234 5678 9012."
                    ),
                },
            )
        assert response.status_code == 200
        assert response.json()["decision"] == "AUTO_PATH"
        assert response.json()["ai_can_close"] is False
        assert response.json()["department_id"] == "DEPT-X"

        with test_sessions() as session:
            assert session.scalar(select(func.count()).select_from(Grievance)) == 0
            audit = session.scalar(select(AuditLog))
            assert audit is not None
            assert audit.actor == "AI_SYSTEM"
            assert audit.action == "POLICY_EVALUATED"
            assert audit.model == "rules"
            assert audit.reasoning == "POLICY_RULES:NONE"
            for pii in (
                "Priya Sharma",
                "42 Cedar Road",
                "9876543210",
                "help@example.org",
                "1234 5678 9012",
            ):
                assert pii not in audit.reasoning
    finally:
        app.dependency_overrides.pop(get_db, None)
        del app.state.database_engine
        engine.dispose()


def test_policy_endpoint_screens_complaint_and_rejects_invalid_confidence():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    app.state.database_engine = engine
    test_sessions = sessionmaker(engine)

    def override_get_db():
        with test_sessions() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            response = client.post(
                "/policy/evaluate",
                json={
                    "category_id": "UNKNOWN",
                    "confidence": "not-a-number",
                    "complaint_text": "I am in danger.",
                },
            )
        assert response.status_code == 200
        result = response.json()
        assert result["decision"] == "HUMAN_REVIEW"
        assert result["urgent_alert"] is True
        assert "CONFIDENCE_INVALID" in result["matched_rules"]
        with test_sessions() as session:
            audit = session.scalar(select(AuditLog))
            assert audit is not None
            assert audit.confidence is None
            assert session.scalar(select(func.count()).select_from(Grievance)) == 0
    finally:
        app.dependency_overrides.pop(get_db, None)
        del app.state.database_engine
        engine.dispose()
