from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents.intake import ExtractedProblem, IntakeAgent, IntakeExtraction, SafetyAssessment
from app.db.models import (
    AuditLog,
    Base,
    CaseMemoryEmbedding,
    Category,
    Department,
    DuplicateAssessment,
    Grievance,
    History,
    MemoryIndexState,
    OfficerUser,
    OutboxEvent,
    SlaAlert,
    TicketAccess,
    install_audit_append_only,
)
from app.main import app

_COMPLAINT = "A water supply outage is affecting Ward 4."
_OFFICER_PASSWORD = "officer-test-password"
_SUPERVISOR_PASSWORD = "supervisor-test-password"


class FakeLLM:
    def __init__(self, *, sensitive_category=False):
        self.sensitive_category = sensitive_category

    def generate_json(self, _prompt, response_model):
        assert response_model is IntakeExtraction
        category_id = "CAT-SENSITIVE" if self.sensitive_category else "CAT-WATER"
        return IntakeExtraction(
            language="English",
            english_version=_COMPLAINT,
            problems=[ExtractedProblem(
                category_id=category_id,
                description="Water service is unavailable.",
                location="Ward 4",
                evidence=_COMPLAINT,
                sentiment="negative",
            )],
            selected_problem_index=0,
        )

    def check_safety(self, _text, response_model):
        assert response_model is SafetyAssessment
        return SafetyAssessment(
            danger_detected=False,
            sensitive_matter_detected=False,
        )


class FakeWorkflowEmbedder:
    model_name = "test/fake-e5"

    def embed_query(self, _text):
        return [1.0, 0.0]

    def embed_passages(self, texts):
        return [[1.0, 0.0] for _ in texts]


class RecordingAdapter:
    def __init__(self, *, fail_work_orders=False):
        self.fail_work_orders = fail_work_orders
        self.work_orders = []
        self.citizen_messages = []

    def send_work_order(self, payload):
        self.work_orders.append(payload)
        if self.fail_work_orders:
            raise TimeoutError("contact details must not enter this error")

    def send_citizen_message(self, payload):
        self.citizen_messages.append(payload)


@pytest.fixture
def workflow_factory(monkeypatch):
    monkeypatch.setenv("DEMO_OFFICER_USERNAME", "demo-officer")
    monkeypatch.setenv("DEMO_OFFICER_PASSWORD", _OFFICER_PASSWORD)
    monkeypatch.setenv("DEMO_SUPERVISOR_USERNAME", "demo-supervisor")
    monkeypatch.setenv("DEMO_SUPERVISOR_PASSWORD", _SUPERVISOR_PASSWORD)

    @contextmanager
    def create(*, sensitive_category=False, adapter=None):
        database_engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        install_audit_append_only(database_engine)
        Base.metadata.create_all(database_engine)
        with Session(database_engine) as session:
            session.add(Department(
                department_id="DEPT-WATER",
                department_name="Invented Water Department",
                data={},
            ))
            session.add_all([
                Category(
                    category_id="CAT-WATER",
                    category="Invented water category",
                    subcategory="Water supply outage",
                    department_id="DEPT-WATER",
                    default_assignee="Invented Water Officer",
                    sla_days=4,
                    sensitive=False,
                    identity_hiding=False,
                    default_priority="NORMAL",
                    auto_resolution_allowed=True,
                ),
                Category(
                    category_id="CAT-SENSITIVE",
                    category="Invented sensitive category",
                    subcategory="Private matter",
                    department_id="DEPT-WATER",
                    default_assignee="Invented Sensitive Officer",
                    sla_days=2,
                    sensitive=True,
                    identity_hiding=True,
                    default_priority="HIGH",
                    auto_resolution_allowed=False,
                ),
            ])
            session.commit()

        app.state.database_engine = database_engine
        app.state.intake_agent = IntakeAgent(
            FakeLLM(sensitive_category=sensitive_category)
        )
        app.state.memory_embedder = FakeWorkflowEmbedder()
        app.state.action_adapter = adapter or RecordingAdapter()
        try:
            with TestClient(app) as client:
                yield client, database_engine, app.state.action_adapter
        finally:
            del app.state.database_engine
            del app.state.intake_agent
            del app.state.action_adapter
            if hasattr(app.state, "memory_embedder"):
                del app.state.memory_embedder
            if hasattr(app.state, "memory_embedding_error"):
                del app.state.memory_embedding_error
            database_engine.dispose()

    return create


def login(client, role):
    username = f"demo-{role}"
    password = _OFFICER_PASSWORD if role == "officer" else _SUPERVISOR_PASSWORD
    response = client.post(
        "/officer/auth/login",
        json={"username": username, "password": password},
    )
    assert response.status_code == 200, response.text
    return {
        "Authorization": f"Bearer {response.json()['access_token']}",
    }


def test_department_bottleneck_insights_require_supervisor(workflow_factory):
    with workflow_factory() as (client, _engine, _adapter):
        officer_headers = login(client, "officer")
        supervisor_headers = login(client, "supervisor")
        denied = client.get(
            "/officer/insights/departments",
            headers=officer_headers,
        )
        assert denied.status_code == 403
        response = client.get(
            "/officer/insights/departments",
            headers=supervisor_headers,
        )
        assert response.status_code == 200, response.text
        assert isinstance(response.json(), list)


def submit_ticket(client):
    draft = client.post(
        "/intake/drafts",
        json={"text": _COMPLAINT, "language": "English"},
    )
    assert draft.status_code == 200, draft.text
    result = draft.json()
    confirmed = client.post(
        f"/intake/drafts/{result['draft']['draft_id']}/confirm",
        headers={"Authorization": f"Bearer {result['access_token']}"},
    )
    assert confirmed.status_code == 200, confirmed.text
    value = confirmed.json()
    return value["reference_no"], {
        "Authorization": f"Bearer {value['ticket_access_token']}",
    }


def test_officer_routes_require_login_and_supervisor_role(workflow_factory):
    with workflow_factory() as (client, _engine, _adapter):
        assert client.get("/officer/cases").status_code == 401
        reference, _citizen_headers = submit_ticket(client)
        officer_headers = login(client, "officer")
        supervisor_headers = login(client, "supervisor")

        forbidden = client.post(
            f"/officer/cases/{reference}/reassign",
            headers=officer_headers,
            json={"department_id": "DEPT-WATER", "assignee": "Officer"},
        )
        assert forbidden.status_code == 403
        allowed = client.post(
            f"/officer/cases/{reference}/reassign",
            headers=supervisor_headers,
            json={"department_id": "DEPT-WATER", "assignee": "Invented Officer"},
        )
        assert allowed.status_code == 200

        with Session(_engine) as session:
            users = session.scalars(select(OfficerUser)).all()
            assert len(users) == 2
            assert all(_OFFICER_PASSWORD not in user.password_hash for user in users)
            assert all("pbkdf2_sha256$" in user.password_hash for user in users)


def test_officer_can_claim_submitted_case_and_start_work(workflow_factory):
    adapter = RecordingAdapter()
    with workflow_factory(adapter=adapter) as (client, engine, _):
        reference, _citizen_headers = submit_ticket(client)
        with Session(engine) as session:
            grievance = session.scalar(select(Grievance))
            grievance.status = "SUBMITTED"
            session.commit()
        officer_headers = login(client, "officer")
        claimed = client.post(
            f"/officer/cases/{reference}/claim",
            headers=officer_headers,
        )

        assert claimed.status_code == 200, claimed.text
        assert claimed.json()["status"] == "IN_PROGRESS"
        assert claimed.json()["assignee"] == "demo-officer"
        assert len(adapter.work_orders) == 2
        assert len(adapter.citizen_messages) == 2
        with Session(engine) as session:
            grievance = session.scalar(select(Grievance))
            assert grievance.status == "IN_PROGRESS"


def test_sensitive_case_requires_supervisor_and_view_is_audited(workflow_factory):
    with workflow_factory(sensitive_category=True) as (client, engine, _adapter):
        reference, _citizen_headers = submit_ticket(client)
        officer_headers = login(client, "officer")
        supervisor_headers = login(client, "supervisor")

        denied = client.get(
            f"/officer/cases/{reference}", headers=officer_headers
        )
        assert denied.status_code == 403
        pending = client.get("/officer/approvals", headers=supervisor_headers)
        assert pending.status_code == 200
        assert [item["reference_no"] for item in pending.json()] == [reference]
        approved = client.post(
            f"/officer/approvals/{reference}/resolve",
            headers=supervisor_headers,
            json={"decision": "APPROVE", "assignee": "Invented Sensitive Officer"},
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["status"] == "APPROVED"
        with Session(engine) as session:
            grievance = session.scalar(select(Grievance))
            assert grievance.sensitive is True
            assert grievance.status == "ASSIGNED"

        viewed = client.get(
            f"/officer/cases/{reference}", headers=supervisor_headers
        )
        assert viewed.status_code == 200
        assert viewed.json()["original_text"] == _COMPLAINT
        with Session(engine) as session:
            view_events = session.scalars(
                select(AuditLog).where(AuditLog.action == "SENSITIVE_CASE_VIEWED")
            ).all()
            assert len(view_events) == 1
            assert view_events[0].actor == "demo-supervisor"


def test_double_confirmation_does_not_double_send_outbox_events(workflow_factory):
    adapter = RecordingAdapter()
    with workflow_factory(adapter=adapter) as (client, engine, _):
        draft = client.post(
            "/intake/drafts",
            json={
                "text": f"{_COMPLAINT} Call 9876543210 or email help@example.org.",
                "language": "English",
            },
        ).json()
        path = f"/intake/drafts/{draft['draft']['draft_id']}/confirm"
        headers = {"Authorization": f"Bearer {draft['access_token']}"}
        first = client.post(path, headers=headers)
        second = client.post(path, headers=headers)

        assert first.status_code == second.status_code == 200
        assert second.json()["already_confirmed"] is True
        assert first.json()["decision"] == "HUMAN_REVIEW"
        assert len(adapter.work_orders) == 0
        assert len(adapter.citizen_messages) == 0
        supervisor_headers = login(client, "supervisor")
        approved = client.post(
            f"/officer/approvals/{first.json()['reference_no']}/resolve",
            headers=supervisor_headers,
            json={"decision": "APPROVE", "assignee": "Invented Water Officer"},
        )
        assert approved.status_code == 200, approved.text
        assert len(adapter.work_orders) == 1
        assert len(adapter.citizen_messages) == 1
        outbound = str(adapter.work_orders + adapter.citizen_messages)
        assert _COMPLAINT not in outbound
        assert "9876543210" not in outbound
        assert "help@example.org" not in outbound
        with Session(engine) as session:
            events = session.scalars(select(OutboxEvent)).all()
            assert len(events) == 2
            assert len({event.idempotency_key for event in events}) == 2


def test_webhook_failure_is_retried_and_visible_without_raw_error(workflow_factory):
    adapter = RecordingAdapter(fail_work_orders=True)
    with workflow_factory(adapter=adapter) as (client, _engine, _):
        reference, _citizen_headers = submit_ticket(client)
        supervisor_headers = login(client, "supervisor")
        detail = client.get(
            f"/officer/cases/{reference}", headers=supervisor_headers
        )

        assert detail.status_code == 200
        failed = next(event for event in detail.json()["outbox"]
                      if event["event_type"] == "WORK_ORDER")
        assert failed["status"] == "FAILED"
        assert failed["attempts"] == 3
        assert failed["last_error"] == "TimeoutError"
        assert "contact details" not in failed["last_error"]
        assert len(adapter.work_orders) == 3
        adapter.fail_work_orders = False
        retried = client.post(
            f"/officer/outbox/{failed['id']}/retry",
            headers=supervisor_headers,
        )
        assert retried.status_code == 200
        assert retried.json()["status"] == "SENT"
        assert retried.json()["attempts"] == 4


def test_citizen_dispute_reopens_case_and_confirmation_is_required_for_close(
    workflow_factory,
):
    with workflow_factory() as (client, _engine, _adapter):
        reference, citizen_headers = submit_ticket(client)
        officer_headers = login(client, "officer")
        proposed = client.post(
            f"/officer/cases/{reference}/resolution",
            headers=officer_headers,
            json={"proposal_text": "The reported service fault has been repaired."},
        )
        assert proposed.status_code == 200, proposed.text

        premature_close = client.post(
            f"/officer/cases/{reference}/close", headers=officer_headers
        )
        assert premature_close.status_code == 409
        tracked = client.get(
            f"/intake/tickets/{reference}/track", headers=citizen_headers
        )
        assert tracked.json()["citizen_decision"] == "AWAITING"
        disputed = client.post(
            f"/intake/tickets/{reference}/resolution/dispute",
            headers=citizen_headers,
        )
        assert disputed.status_code == 200
        assert disputed.json()["status"] == "REOPENED"

        with Session(_engine) as session:
            grievance = session.scalar(select(Grievance))
            assert grievance.status == "REOPENED"


def test_explicit_citizen_confirmation_allows_human_close(workflow_factory):
    with workflow_factory() as (client, engine, _adapter):
        reference, citizen_headers = submit_ticket(client)
        officer_headers = login(client, "officer")
        response = client.post(
            f"/officer/cases/{reference}/resolution",
            headers=officer_headers,
            json={"proposal_text": "The reported service fault has been repaired."},
        )
        assert response.status_code == 200
        confirmed = client.post(
            f"/intake/tickets/{reference}/resolution/confirm",
            headers=citizen_headers,
        )
        assert confirmed.status_code == 200
        closed = client.post(
            f"/officer/cases/{reference}/close", headers=officer_headers
        )
        assert closed.status_code == 200
        with Session(engine) as session:
            grievance = session.scalar(select(Grievance))
            assert grievance.status == "CLOSED"
            assert grievance.closed_by == "demo-officer"


def test_category_change_never_lowers_sensitive_or_review_decision(workflow_factory):
    with workflow_factory() as (client, engine, _adapter):
        reference, _citizen_headers = submit_ticket(client)
        supervisor_headers = login(client, "supervisor")
        raised = client.post(
            f"/officer/cases/{reference}/category",
            headers=supervisor_headers,
            json={"category_id": "CAT-SENSITIVE"},
        )
        assert raised.status_code == 200
        lowered_category = client.post(
            f"/officer/cases/{reference}/category",
            headers=supervisor_headers,
            json={"category_id": "CAT-WATER"},
        )
        assert lowered_category.status_code == 200
        assert lowered_category.json()["sensitive"] is True
        assert lowered_category.json()["decision"] == "HUMAN_REVIEW"

        with Session(engine) as session:
            grievance = session.scalar(select(Grievance))
            access = session.scalar(select(TicketAccess))
            assert grievance.sensitive is True
            assert grievance.identity_hiding is True
            assert access.policy_decision == "HUMAN_REVIEW"


def test_five_same_confirmed_complaints_keep_five_tickets_and_group_once(
    workflow_factory,
    monkeypatch,
):
    from app.agents import intake as intake_module

    monkeypatch.setattr(
        intake_module,
        "_verified_location",
        lambda *_args, **_kwargs: {
            "value": "Invented Ward 9",
            "verified": True,
            "status": "verified",
        },
    )
    adapter = RecordingAdapter()
    with workflow_factory(adapter=adapter) as (client, engine, _):
        references = [submit_ticket(client)[0] for _ in range(5)]

        assert len(set(references)) == 5
        with Session(engine) as session:
            grievances = session.scalars(
                select(Grievance).order_by(Grievance.id)
            ).all()
            incidents = {grievance.incident_id for grievance in grievances}
            assessments = session.scalars(select(DuplicateAssessment)).all()
            citizen_events = session.scalars(
                select(OutboxEvent).where(OutboxEvent.event_type == "CITIZEN_MESSAGE")
            ).all()
            policies = session.scalars(select(TicketAccess)).all()

            assert len(grievances) == 5
            assert len(incidents) == 1
            assert len(citizen_events) == 5
            assert len({event.grievance_id for event in citizen_events}) == 5
            assert sum(item.status == "GROUPED" for item in assessments) == 4
            assert all(item.policy_decision == "AUTO_PATH" for item in policies)
        assert len(adapter.citizen_messages) == 5

        officer_headers = login(client, "officer")
        separated = client.post(
            f"/officer/cases/{references[-1]}/duplicate/ungroup",
            headers=officer_headers,
        )
        assert separated.status_code == 200
        with Session(engine) as session:
            groups = {
                case.incident_id
                for case in session.scalars(select(Grievance)).all()
            }
            assert len(groups) == 2


def test_unverified_place_only_suggests_and_does_not_group(workflow_factory):
    with workflow_factory() as (client, engine, _adapter):
        submit_ticket(client)
        submit_ticket(client)

        with Session(engine) as session:
            grievances = session.scalars(
                select(Grievance).order_by(Grievance.id)
            ).all()
            assessments = session.scalars(select(DuplicateAssessment)).all()
            assert assessments[1].status == "SUGGESTED"
            assert grievances[0].incident_id != grievances[1].incident_id


def test_embedding_failure_uses_visible_suggestion_only_fallback(
    workflow_factory, monkeypatch
):
    def fail_model_load(_model_name):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr("app.main.get_local_e5_embedder", fail_model_load)
    with workflow_factory() as (client, engine, _adapter):
        del app.state.memory_embedder
        first_reference, _ = submit_ticket(client)
        second_reference, _ = submit_ticket(client)

        with Session(engine) as session:
            second = session.scalar(
                select(Grievance).where(
                    Grievance.reference_no == second_reference
                )
            )
            assessment = session.get(DuplicateAssessment, second.id)
            first = session.scalar(
                select(Grievance).where(
                    Grievance.reference_no == first_reference
                )
            )
            assert assessment.status == "SUGGESTED"
            assert "LEXICAL FALLBACK" in assessment.reason
            assert second.incident_id != first.incident_id

        officer_headers = login(client, "officer")
        detail = client.get(
            f"/officer/cases/{second_reference}",
            headers=officer_headers,
        ).json()
        memory = client.get(
            f"/officer/cases/{second_reference}/memory",
            headers=officer_headers,
        ).json()
        assert detail["duplicate"]["matching_mode"] == "LEXICAL_FALLBACK"
        assert memory["matching_mode"] == "LEXICAL_FALLBACK"
        assert "suggestion-only" in memory["message"]


def test_sensitive_case_memory_is_excluded_without_embedding_call(workflow_factory):
    with workflow_factory(sensitive_category=True) as (client, _engine, _adapter):
        reference, _citizen_headers = submit_ticket(client)
        supervisor_headers = login(client, "supervisor")
        response = client.get(
            f"/officer/cases/{reference}/memory",
            headers=supervisor_headers,
        )

        assert response.status_code == 200
        assert response.json()["matches"] == []
        assert "sensitive complaints are excluded" in response.json()["message"]


def test_officer_case_memory_uses_masked_history_and_keeps_policy_unchanged(
    workflow_factory,
):
    class FakeEmbedder:
        model_name = "test/fake-e5"

        def embed_query(self, _text):
            return [1.0, 0.0]

        def embed_passages(self, _texts):
            return [[1.0, 0.0]]

    with workflow_factory() as (client, engine, _adapter):
        reference, _citizen_headers = submit_ticket(client)
        officer_headers = login(client, "officer")
        with Session(engine) as session:
            session.add(CaseMemoryEmbedding(
                source_type="history",
                source_id="HIST-INVENTED",
                category_id="CAT-WATER",
                masked_text="The water supply is broken.",
                embedding=[1.0, 0.0],
                resolution_text="The water line was repaired.",
                days_taken=3,
                feedback="Helpful.",
            ))
            session.add(MemoryIndexState(
                id=1,
                model_name="test/fake-e5",
            ))
            session.commit()
        app.state.memory_embedder = FakeEmbedder()

        before = client.get(
            f"/officer/cases/{reference}", headers=officer_headers
        ).json()["policy_decision"]
        response = client.get(
            f"/officer/cases/{reference}/memory",
            headers=officer_headers,
        )
        after = client.get(
            f"/officer/cases/{reference}", headers=officer_headers
        ).json()["policy_decision"]

        assert response.status_code == 200
        assert response.json()["matches"][0]["case_id"] == "HIST-INVENTED"
        assert response.json()["matches"][0]["days_taken"] == 3
        assert after == before


def test_sla_clock_percentile_alert_acknowledge_and_escalation(workflow_factory):
    with workflow_factory() as (client, engine, _adapter):
        reference, _citizen_headers = submit_ticket(client)
        supervisor_headers = login(client, "supervisor")
        today = date.today()
        with Session(engine) as session:
            session.add_all([
                History(
                    grievance_id=f"HIST-P80-{index}",
                    complaint_text="Invented historical report",
                    category_id="CAT-WATER",
                    submission_date=today - timedelta(days=days),
                    resolution_date=today,
                    status="RESOLVED",
                    sensitive=False,
                    identity_hiding=False,
                    data={},
                )
                for index, days in enumerate((1, 2, 3, 10))
            ])
            session.commit()

        now = datetime.now(timezone.utc)
        clock = client.post(
            "/officer/sla/test-clock",
            headers=supervisor_headers,
            json={"enabled": True, "frozen_at": (now + timedelta(days=9)).isoformat()},
        )
        assert clock.status_code == 200
        assert clock.json()["label"] == "TEST CLOCK"
        first_run = client.post("/officer/sla/run", headers=supervisor_headers)
        assert first_run.status_code == 200
        alerts = client.get("/officer/sla/alerts", headers=supervisor_headers)
        assert alerts.status_code == 200
        alert = next(item for item in alerts.json()["alerts"]
                     if item["reference_no"] == reference)
        assert alert["risk_state"] == "AT_RISK"
        assert alert["historical_sample_size"] == 4
        assert alert["expected_days"] > 10

        clock = client.post(
            "/officer/sla/test-clock",
            headers=supervisor_headers,
            json={"enabled": True, "frozen_at": (now + timedelta(days=12)).isoformat()},
        )
        assert clock.status_code == 200
        client.post("/officer/sla/run", headers=supervisor_headers)
        breached = client.get(
            "/officer/sla/alerts", headers=supervisor_headers
        ).json()["alerts"]
        alert = next(item for item in breached if item["reference_no"] == reference)
        assert alert["risk_state"] == "BREACHED"

        ack = client.post(
            f"/officer/sla/alerts/{alert['id']}/acknowledge",
            headers=supervisor_headers,
        )
        escalation = client.post(
            f"/officer/sla/alerts/{alert['id']}/escalate",
            headers=supervisor_headers,
        )
        assert ack.status_code == escalation.status_code == 200
        with Session(engine) as session:
            case_alerts = session.scalars(
                select(SlaAlert).where(SlaAlert.grievance_id == 1)
            ).all()
            assert len(case_alerts) == 1
            assert case_alerts[0].risk_state == "BREACHED"
            assert case_alerts[0].acknowledged_by == "demo-supervisor"
            assert case_alerts[0].escalated_by == "demo-supervisor"

        disabled = client.post(
            "/officer/sla/test-clock",
            headers=supervisor_headers,
            json={"enabled": False},
        )
        assert disabled.status_code == 200
        assert disabled.json()["enabled"] is False
