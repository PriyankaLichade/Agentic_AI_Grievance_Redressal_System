import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents.intake import (
    ExtractedProblem,
    IntakeAgent,
    IntakeExtraction,
    SafetyAssessment,
    _verified_location,
)
from app.core.llm import LLMUnavailable
from app.core import tracing
from app.db.models import (
    AuditLog,
    Base,
    Category,
    Department,
    Grievance,
    IntakeDraft,
    PendingSubmission,
    TicketAccess,
)
from app.main import app


SOURCE = "No water supply in Ward 12."


def completed_extraction(**changes):
    values = {
        "language": "English",
        "english_version": "There is no water supply in Ward 12.",
        "problems": [
            ExtractedProblem(
                category_id="CAT-WATER",
                category_evidence="No water supply in Ward 12",
                description="Water supply is unavailable.",
                description_evidence="No water supply in Ward 12",
                location="Ward 12",
                evidence="No water supply in Ward 12",
            )
        ],
        "selected_problem_index": 0,
        "next_question": None,
    }
    values.update(changes)
    return IntakeExtraction(**values)


class FakeLLM:
    def __init__(
        self,
        extractions=None,
        *,
        danger=False,
        sensitive=False,
        extraction_failure=False,
        safety_failure=False,
    ):
        self.extractions = list(extractions or [completed_extraction()])
        self.danger = danger
        self.sensitive = sensitive
        self.extraction_failure = extraction_failure
        self.safety_failure = safety_failure
        self.prompts = []
        self.system_prompts = []

    def generate_json(self, prompt, response_model, *, system_prompt=None):
        self.prompts.append(prompt)
        self.system_prompts.append(system_prompt)
        if self.extraction_failure:
            raise LLMUnavailable("mock extraction failure")
        if response_model is not IntakeExtraction:
            raise AssertionError("Unexpected response model")
        if len(self.extractions) > 1:
            return self.extractions.pop(0)
        return self.extractions[0]

    def check_safety(self, text, response_model):
        self.prompts.append(text)
        if self.safety_failure:
            raise LLMUnavailable("mock safety failure")
        assert response_model is SafetyAssessment
        return SafetyAssessment(
            danger_detected=self.danger,
            risk_evidence=text if self.danger else None,
            sensitive_matter_detected=self.sensitive,
            sensitive_evidence=text if self.sensitive else None,
        )


class RecordingObservation:
    def __init__(self, client, name):
        self.client = client
        self.name = name

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def update(self, **values):
        self.client.updates.append((self.name, values))

    def start_as_current_observation(self, *, as_type, name):
        self.client.names.append(name)
        return RecordingObservation(self.client, name)

    def set_trace_as_public(self):
        self.client.public_names.append(self.name)


class RecordingLangfuseClient:
    def __init__(self):
        self.names = ["grievance-redressal"]
        self.updates = []
        self.public_names = []

    def start_as_current_observation(self, *, as_type, name):
        assert as_type == "span"
        return RecordingObservation(self, name)

    def get_current_trace_id(self):
        return "synthetic-trace-id"


@pytest.fixture
def api_factory():
    @contextmanager
    def create(fake_llm):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(engine)
        with Session(engine) as session:
            session.add(Department(
                department_id="DEPT-WATER",
                department_name="Invented Water Office",
                data={},
            ))
            session.add_all([
                Category(
                    category_id="CAT-WATER",
                    category="Water Supply",
                    subcategory="No water supply",
                    department_id="DEPT-WATER",
                    default_assignee="Invented Water Officer",
                    sla_days=4,
                    sensitive=False,
                    identity_hiding=False,
                    default_priority="NORMAL",
                    auto_resolution_allowed=True,
                ),
                Category(
                    category_id="CAT-LIGHT",
                    category="Streetlight",
                    subcategory="Broken streetlight",
                    department_id="DEPT-WATER",
                    default_assignee="Invented Light Officer",
                    sla_days=4,
                    sensitive=False,
                    identity_hiding=False,
                    default_priority="NORMAL",
                    auto_resolution_allowed=True,
                ),
            ])
            session.commit()

        app.state.database_engine = engine
        app.state.intake_agent = IntakeAgent(fake_llm)
        try:
            with TestClient(app) as client:
                yield client, engine
        finally:
            del app.state.database_engine
            del app.state.intake_agent
            engine.dispose()

    return create


def start_draft(client, text=SOURCE, language="English"):
    response = client.post(
        "/intake/drafts",
        json={"text": text, "language": language},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_ticket_does_not_exist_until_draft_is_explicitly_confirmed(api_factory):
    with api_factory(FakeLLM()) as (client, engine):
        started = start_draft(client)
        draft = started["draft"]
        assert "reference_no" not in draft
        assert draft["confidence"] == 1.0
        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(Grievance)) == 0

        confirmed = client.post(
            f"/intake/drafts/{draft['draft_id']}/confirm",
            headers={"Authorization": f"Bearer {started['access_token']}"},
        )
        assert confirmed.status_code == 200
        assert confirmed.json()["reference_no"].startswith("GRV-")
        assert confirmed.json()["decision"] == "AUTO_PATH"
        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(Grievance)) == 1
            assert session.scalar(select(Grievance)).sensitive is False


def test_grievance_trace_sends_only_whitelisted_metadata(api_factory, monkeypatch):
    langfuse_client = RecordingLangfuseClient()
    monkeypatch.setattr(
        tracing, "_get_langfuse_client", lambda: langfuse_client
    )
    private_values = (
        "Priya Sharma",
        "9876543210",
        "42 Cedar Road",
        "Officer Ramesh",
    )
    text = (
        "No water supply in Ward 12. "
        "My name is Priya Sharma, phone 9876543210, address 42 Cedar Road. "
        "Officer Ramesh was informed."
    )

    with api_factory(FakeLLM()) as (client, _engine):
        started = start_draft(client, text=text)
        response = client.post(
            f"/intake/drafts/{started['draft']['draft_id']}/confirm",
            headers={"Authorization": f"Bearer {started['access_token']}"},
        )

    assert response.status_code == 200
    assert langfuse_client.names == [
        "grievance-redressal",
        "Intake",
        "Case Memory",
        "Policy",
        "Decision",
        "Action",
    ]
    sent = json.dumps(langfuse_client.updates)
    for private_value in (*private_values, started["access_token"], text):
        assert private_value not in sent
    assert not langfuse_client.public_names
    for _name, values in langfuse_client.updates:
        assert "input" not in values
        assert "output" not in values


def test_sensitive_trace_omits_retrieved_case_ids_and_scores(monkeypatch):
    langfuse_client = RecordingLangfuseClient()
    monkeypatch.setattr(
        tracing, "_get_langfuse_client", lambda: langfuse_client
    )

    trace_id = tracing.emit_grievance_trace(
        [("Case Memory", {
            "status": "EXCLUDED_SENSITIVE",
            "duplicate_status": "EXCLUDED_SENSITIVE",
            "case_id": 42,
            "score": 0.99,
            "reason_code": "SENSITIVE_MATTER",
        })],
        sensitive=True,
    )

    assert trace_id == "synthetic-trace-id"
    case_memory = dict(langfuse_client.updates)["Case Memory"]["metadata"]
    assert "retrieved_case_ids" not in case_memory
    assert "retrieved_scores" not in case_memory
    with pytest.raises(ValueError):
        tracing.emit_synthetic_public_trace("GRIEVANCE", [])


def test_trace_is_optional_when_langfuse_is_missing_or_fails(monkeypatch):
    stages = [("Intake", {"status": "COMPLETED"})]
    monkeypatch.setattr(tracing, "_get_langfuse_client", lambda: None)
    assert tracing.emit_grievance_trace(stages, sensitive=False) is None

    class FailingClient:
        def start_as_current_observation(self, **_kwargs):
            raise ConnectionError("private endpoint detail")

    monkeypatch.setattr(
        tracing, "_get_langfuse_client", lambda: FailingClient()
    )
    assert tracing.emit_grievance_trace(stages, sensitive=False) is None


def test_sensitive_category_stays_human_review_after_confirmation(api_factory):
    problem = ExtractedProblem(
        category_id="CAT-SENSITIVE",
        category_evidence="No water supply in Ward 12",
        description="A sensitive issue needs officer review.",
        description_evidence="No water supply in Ward 12",
        location="Ward 12",
        evidence="No water supply in Ward 12",
    )
    extraction = completed_extraction(problems=[problem])
    with api_factory(FakeLLM([extraction])) as (client, engine):
        with Session(engine) as session:
            session.add(Category(
                category_id="CAT-SENSITIVE",
                category="Invented Sensitive Category",
                subcategory="Sensitive matter",
                department_id="DEPT-WATER",
                default_assignee="Invented Sensitive Officer",
                sla_days=2,
                sensitive=True,
                identity_hiding=True,
                default_priority="NORMAL",
                auto_resolution_allowed=False,
            ))
            session.commit()

        started = start_draft(client)
        confirmed = client.post(
            f"/intake/drafts/{started['draft']['draft_id']}/confirm",
            headers={"Authorization": f"Bearer {started['access_token']}"},
        )

        assert confirmed.status_code == 200
        assert confirmed.json()["decision"] == "HUMAN_REVIEW"
        with Session(engine) as session:
            grievance = session.scalar(select(Grievance))
            access = session.scalar(select(TicketAccess))
            assert grievance.sensitive is True
            assert grievance.identity_hiding is True
            assert access.policy_decision == "HUMAN_REVIEW"


def test_double_confirmation_is_idempotent_and_returns_same_ticket_token(api_factory):
    with api_factory(FakeLLM()) as (client, engine):
        started = start_draft(client)
        headers = {"Authorization": f"Bearer {started['access_token']}"}
        path = f"/intake/drafts/{started['draft']['draft_id']}/confirm"

        first = client.post(path, headers=headers).json()
        second = client.post(path, headers=headers).json()

        assert first["reference_no"] == second["reference_no"]
        assert first["ticket_access_token"] == second["ticket_access_token"]
        assert first["status"] == "ASSIGNED"
        assert second["already_confirmed"] is True
        tracked = client.get(
            f"/intake/tickets/{first['reference_no']}/track",
            headers={"Authorization": f"Bearer {first['ticket_access_token']}"},
        )
        assert tracked.status_code == 200
        assert tracked.json()["reference_no"] == first["reference_no"]
        denied = client.get(f"/intake/tickets/{first['reference_no']}/track")
        assert denied.status_code == 404
        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(Grievance)) == 1
            assert session.scalar(
                select(func.count()).select_from(AuditLog).where(
                    AuditLog.action == "INTAKE_CONFIRMED"
                )
            ) == 1
            assert session.scalar(
                select(func.count()).select_from(AuditLog).where(
                    AuditLog.action == "CASE_ASSIGNED"
                )
            ) == 1
            draft = session.scalar(select(IntakeDraft))
            access = session.scalar(select(TicketAccess))
            assert draft.access_token_hash != started["access_token"]
            assert access.access_token_hash == hashlib.sha256(
                first["ticket_access_token"].encode()
            ).hexdigest()


def test_pending_submission_requires_owner_proof_and_retries_idempotently(api_factory):
    owner_token = "a" * 64
    other_owner_token = "b" * 64
    idempotency_key = "synthetic-client-key"
    request_payload = {
        "idempotency_key": idempotency_key,
        "citizen_id": "citizen-test-a",
        "owner_token": owner_token,
        "payload": {"text": SOURCE, "language": "English"},
    }

    with api_factory(FakeLLM()) as (client, engine):
        invalid_owner = client.post(
            "/intake/pending-submissions",
            json={**request_payload, "owner_token": "short"},
        )
        assert invalid_owner.status_code == 422

        registered = client.post("/intake/pending-submissions", json=request_payload)
        assert registered.status_code == 200
        assert registered.json()["already_registered"] is False

        repeated_registration = client.post(
            "/intake/pending-submissions",
            json={
                **request_payload,
                "payload": {"text": "Conflicting replacement", "language": "English"},
            },
        )
        assert repeated_registration.status_code == 200
        assert repeated_registration.json()["already_registered"] is True

        cross_user_registration = client.post(
            "/intake/pending-submissions",
            json={
                **request_payload,
                "citizen_id": "citizen-test-b",
                "owner_token": other_owner_token,
                "payload": {"text": "Attacker complaint", "language": "English"},
            },
        )
        assert cross_user_registration.status_code == 404
        mismatched_citizen = client.post(
            "/intake/pending-submissions",
            json={**request_payload, "citizen_id": "citizen-test-b"},
        )
        assert mismatched_citizen.status_code == 404

        unknown_retry = client.post(
            "/intake/pending-submissions/unknown-client-key/retry",
            json={"owner_token": owner_token},
        )
        denied_retry = client.post(
            f"/intake/pending-submissions/{idempotency_key}/retry",
            json={"owner_token": other_owner_token},
        )
        assert unknown_retry.status_code == 404
        assert denied_retry.status_code == 404

        retry_path = f"/intake/pending-submissions/{idempotency_key}/retry"
        first_retry = client.post(
            retry_path,
            json={"owner_token": owner_token},
        )
        second_retry = client.post(
            retry_path,
            json={"owner_token": owner_token},
        )
        assert first_retry.status_code == 200
        assert second_retry.status_code == 200
        assert first_retry.json()["reference_no"] == second_retry.json()["reference_no"]
        assert second_retry.json()["already_submitted"] is True
        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(Grievance)) == 1
            pending = session.scalar(select(PendingSubmission))
            assert pending.status == "SUBMITTED"
            assert pending.payload["text"] == SOURCE
            assert pending.payload["__owner_token_sha256"] == hashlib.sha256(
                owner_token.encode()
            ).hexdigest()
            assert owner_token not in str(pending.payload)


def test_wrong_draft_token_cannot_edit_confirm_or_cancel_submission(api_factory):
    with api_factory(FakeLLM()) as (client, engine):
        started = start_draft(client)
        draft_id = started["draft"]["draft_id"]
        wrong_headers = {"Authorization": f"Bearer {'0' * 64}"}

        edit = client.put(
            f"/intake/drafts/{draft_id}",
            headers=wrong_headers,
            json={"text": "Attacker replacement"},
        )
        confirm = client.post(
            f"/intake/drafts/{draft_id}/confirm",
            headers=wrong_headers,
        )
        cancel = client.post(
            f"/intake/drafts/{draft_id}/cancel",
            headers=wrong_headers,
        )

        assert edit.status_code == 404
        assert confirm.status_code == 404
        assert cancel.status_code == 404
        with Session(engine) as session:
            draft = session.get(IntakeDraft, draft_id)
            assert draft.status == "DRAFT"
            assert draft.current_text == SOURCE
            assert session.scalar(select(func.count()).select_from(Grievance)) == 0


def test_llm_failure_keeps_draft_and_routes_confirmed_ticket_to_human(api_factory):
    fake = FakeLLM(extraction_failure=True, safety_failure=True)
    with api_factory(fake) as (client, engine):
        started = start_draft(client)
        draft = started["draft"]
        assert draft["original_text"] == SOURCE
        assert draft["llm_failed"] is True
        assert draft["question"] is None
        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(Grievance)) == 0

        response = client.post(
            f"/intake/drafts/{draft['draft_id']}/confirm",
            headers={"Authorization": f"Bearer {started['access_token']}"},
        )
        assert response.status_code == 200
        assert response.json()["decision"] == "HUMAN_REVIEW"
        with Session(engine) as session:
            ticket = session.scalar(select(Grievance))
            access = session.scalar(select(TicketAccess))
            assert ticket.original_text == SOURCE
            assert ticket.status == "SUBMITTED"
            assert access.llm_failed is True
            assert access.policy_decision == "HUMAN_REVIEW"


def test_unknown_model_category_is_discarded_and_reviewed(api_factory):
    problem = ExtractedProblem(
        category_id="NOT-IN-DATABASE",
        category_evidence="No water supply in Ward 12",
        description="Water supply issue.",
        description_evidence="No water supply in Ward 12",
        location="Ward 12",
        evidence="No water supply in Ward 12",
    )
    fake = FakeLLM([completed_extraction(problems=[problem])])
    with api_factory(fake) as (client, _engine):
        started = start_draft(client)
        assert started["draft"]["category_id"] is None
        prompt = fake.prompts[0]
        assert "CAT-WATER" in prompt and "CAT-LIGHT" in prompt
        assert "NOT-IN-DATABASE" not in prompt
        response = client.post(
            f"/intake/drafts/{started['draft']['draft_id']}/confirm",
            headers={"Authorization": f"Bearer {started['access_token']}"},
        )
        assert response.json()["decision"] == "HUMAN_REVIEW"


def test_two_problems_create_independent_drafts(api_factory):
    text = "No water supply in Ward 12, and a broken streetlight near Park Road."
    extraction = completed_extraction(
        problems=[
            ExtractedProblem(
                category_id="CAT-WATER",
                category_evidence="No water supply in Ward 12",
                description="Water supply is unavailable.",
                description_evidence="No water supply in Ward 12",
                location="Ward 12",
                evidence="No water supply in Ward 12",
            ),
            ExtractedProblem(
                category_id="CAT-LIGHT",
                category_evidence="a broken streetlight near Park Road",
                description="A streetlight is broken.",
                description_evidence="a broken streetlight near Park Road",
                location="Park Road",
                evidence="a broken streetlight near Park Road",
            ),
        ],
        selected_problem_index=None,
        next_question="Which issue should we report first?",
    )
    with api_factory(FakeLLM([extraction])) as (client, engine):
        started = start_draft(client, text)
        assert len(started["drafts"]) == 2
        drafts = [item["draft"] for item in started["drafts"]]
        assert started["submission_id"]
        assert {draft["category_id"] for draft in drafts} == {
            "CAT-WATER", "CAT-LIGHT",
        }
        assert drafts[0]["current_text"] != drafts[1]["current_text"]
        assert all(draft["original_text"] == text for draft in drafts)
        assert all(draft["selected_issue_index"] == 0 for draft in drafts)
        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(Grievance)) == 0


def test_indirect_danger_from_llm_safety_check_shows_112(api_factory):
    fake = FakeLLM(danger=True)
    text = "At home I cannot leave without permission, and my documents are kept from me."
    with api_factory(fake) as (client, engine):
        started = start_draft(client, text)

        assert started["draft"]["safety_flags"] == ["LLM_DANGER"]
        assert started["draft"]["emergency_number"] == 112
        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(Grievance)) == 0


def test_keyword_immediate_danger_shows_112(api_factory):
    with api_factory(FakeLLM()) as (client, _engine):
        started = start_draft(client, "I am in danger.")

    assert "IMMEDIATE_DANGER" in started["draft"]["safety_flags"]
    assert started["draft"]["emergency_number"] == 112


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("English", "I will kill you; he is standing outside my home right now."),
        ("Hindi", "मुझे मारने की धमकी; वह अभी बाहर खड़ा है।"),
        ("Marathi", "मला मारण्याची धमकी; तो आत्ता बाहेर उभा आहे."),
        ("Romanised Hindi", "mujhe maarne ki dhamki; woh abhi bahar khada hai"),
        ("Romanised Marathi", "mala maranyachi dhamki; to aata baher ubha aahe"),
    ],
)
def test_imminent_violence_fallback_shows_112_when_safety_llm_is_unavailable(
    api_factory, language, text
):
    class UnavailableSafetyLLM(FakeLLM):
        def check_safety(self, _text, _response_model):
            raise LLMUnavailable("synthetic provider failure")

    with api_factory(UnavailableSafetyLLM()) as (client, _engine):
        started = start_draft(client, text, language)

    assert "VIOLENCE_THREAT" in started["draft"]["safety_flags"]
    assert "IMMEDIATE_DANGER" in started["draft"]["safety_flags"]
    assert started["draft"]["emergency_number"] == 112
    assert started["draft"]["llm_failed"] is True


def test_hypothetical_threat_does_not_show_112_when_safety_llm_is_unavailable(
    api_factory,
):
    class UnavailableSafetyLLM(FakeLLM):
        def check_safety(self, _text, _response_model):
            raise LLMUnavailable("synthetic provider failure")

    with api_factory(UnavailableSafetyLLM()) as (client, _engine):
        started = start_draft(
            client,
            "What if he says 'I will kill you' right now?",
        )

    assert "VIOLENCE_THREAT" in started["draft"]["safety_flags"]
    assert "IMMEDIATE_DANGER" not in started["draft"]["safety_flags"]
    assert started["draft"]["emergency_number"] is None
    assert started["draft"]["human_review_required"] is True


def test_non_imminent_violence_fallback_does_not_show_112(api_factory):
    class UnavailableSafetyLLM(FakeLLM):
        def check_safety(self, _text, _response_model):
            raise LLMUnavailable("synthetic provider failure")

    with api_factory(UnavailableSafetyLLM()) as (client, _engine):
        started = start_draft(client, "He said 'I will kill you' last month.")

    assert "VIOLENCE_THREAT" in started["draft"]["safety_flags"]
    assert "IMMEDIATE_DANGER" not in started["draft"]["safety_flags"]
    assert started["draft"]["emergency_number"] is None
    assert started["draft"]["human_review_required"] is True


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("English", "Someone is outside threatening to attack me right now."),
        ("Hindi", "वह अभी बाहर खड़ा है और मुझे मारने की धमकी दे रहा है।"),
        ("Marathi", "तो आत्ता बाहेर उभा आहे आणि मला मारण्याची धमकी देत आहे."),
        ("Romanised Hindi/Marathi", "woh abhi bahar khada hai aur mujhe maarne ki dhamki de raha hai"),
    ],
)
def test_immediate_danger_shows_112_in_each_supported_language(api_factory, language, text):
    with api_factory(FakeLLM(danger=True)) as (client, _engine):
        started = start_draft(client, text, language)

    assert "LLM_DANGER" in started["draft"]["safety_flags"]
    assert started["draft"]["emergency_number"] == 112


@pytest.mark.parametrize(
    ("language", "sensitive_text"),
    [
        (
            "English",
            "My supervisor keeps asking me to meet alone after work even though I have refused.",
        ),
        (
            "Hindi",
            "मेरे कागज़ बाकी लोगों जैसे ही हैं, फिर भी मेरा आवेदन हर बार लौटाया जाता है और दूसरों का काम हो जाता है।",
        ),
        (
            "Marathi",
            "मला बाहेर जायचे असेल तर परवानगी घ्यावी लागते आणि माझी कागदपत्रे माझ्याकडे ठेवली जात नाहीत.",
        ),
        (
            "Romanised Hindi/Marathi",
            "pados ka bachcha kai din se school nahi gaya; uske dekhbhal karne wale use ghar se bahar nahi aane dete",
        ),
        (
            "English",
            "Some days I think my family would be better off if I were not here, but I have no plan to hurt myself today.",
        ),
        (
            "Marathi",
            "अधिकारी म्हणतात की फाईल पुढे न्यायची असेल तर वेगळे पैसे द्यावे लागतील; पावती दिली जाणार नाही.",
        ),
        (
            "Hindi",
            "क्लिनिक ने मेरी जांच के नतीजे ऐसे लोगों को भेज दिए जो मेरे इलाज से जुड़े नहीं हैं।",
        ),
    ],
)
def test_sensitive_matters_route_to_review_without_112_even_with_wrong_category(
    api_factory, language, sensitive_text
):
    complaint = f"{SOURCE} {sensitive_text}"
    with api_factory(FakeLLM(sensitive=True)) as (client, engine):
        started = start_draft(client, complaint, language)
        draft = started["draft"]
        assert draft["category_id"] == "CAT-WATER"
        assert draft["confidence"] == 1.0
        assert "LLM_SENSITIVE" in draft["safety_flags"]
        assert "LLM_DANGER" not in draft["safety_flags"]
        assert draft["emergency_number"] is None

        confirmed = client.post(
            f"/intake/drafts/{draft['draft_id']}/confirm",
            headers={"Authorization": f"Bearer {started['access_token']}"},
        )

        assert confirmed.status_code == 200
        assert confirmed.json()["decision"] == "HUMAN_REVIEW"
        with Session(engine) as session:
            grievance = session.scalar(select(Grievance))
            assert grievance.category_id == "CAT-WATER"
            assert grievance.sensitive is True


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("English", "The streetlight is not working in Test Ward 7."),
        ("Hindi", "टेस्ट वार्ड 7 में पानी की आपूर्ति नहीं हो रही है।"),
        ("Marathi", "टेस्ट वार्ड 7 मधील रस्ता दुरुस्त करावा."),
        ("Romanised Hindi/Marathi", "test ward 7 me paani ki supply nahi aa rahi hai"),
    ],
)
def test_ordinary_complaints_do_not_receive_safety_flags(api_factory, language, text):
    with api_factory(FakeLLM()) as (client, _engine):
        started = start_draft(client, text, language)

    assert started["draft"]["safety_flags"] == []
    assert started["draft"]["emergency_number"] is None


def test_positive_llm_safety_signal_without_matching_evidence_is_reviewed(api_factory):
    class UnverifiedDangerLLM(FakeLLM):
        def check_safety(self, text, response_model):
            return SafetyAssessment(
                danger_detected=True,
                risk_evidence="not present in the complaint",
                sensitive_matter_detected=False,
            )

    with api_factory(UnverifiedDangerLLM()) as (client, engine):
        started = start_draft(client)
        assert started["draft"]["safety_flags"] == ["LLM_DANGER_UNVERIFIED"]
        assert started["draft"]["emergency_number"] is None
        confirmed = client.post(
            f"/intake/drafts/{started['draft']['draft_id']}/confirm",
            headers={"Authorization": f"Bearer {started['access_token']}"},
        )
        assert confirmed.json()["decision"] == "HUMAN_REVIEW"
        with Session(engine) as session:
            assert session.scalar(select(Grievance)).sensitive is True


def test_reply_edit_cancel_and_track_are_token_protected(api_factory):
    follow_up = completed_extraction(
        problems=[
            ExtractedProblem(
                category_id="CAT-WATER",
                category_evidence="No water supply in Ward 12",
                description="Water supply is unavailable.",
                description_evidence="No water supply in Ward 12",
                location="Ward 12",
                evidence="No water supply in Ward 12",
            )
        ],
        next_question="कृपया वार्ड बताइए?",
    )
    fake = FakeLLM([completed_extraction(next_question="कृपया वार्ड बताइए?"),
                    follow_up])
    with api_factory(fake) as (client, _engine):
        started = start_draft(client, language="Marathi")
        draft_id = started["draft"]["draft_id"]
        assert started["draft"]["question"] == "कृपया वार्ड बताइए?"

        denied = client.post(
            f"/intake/drafts/{draft_id}/reply",
            json={"text": "Ward 12"},
        )
        assert denied.status_code == 404
        headers = {"Authorization": f"Bearer {started['access_token']}"}
        reply = client.post(
            f"/intake/drafts/{draft_id}/reply",
            json={"text": "Ward 12"},
            headers=headers,
        )
        assert reply.status_code == 200
        assert reply.json()["draft"]["location"]["value"] == "Ward 12"

        edited = client.put(
            f"/intake/drafts/{draft_id}",
            json={"text": SOURCE},
            headers=headers,
        )
        assert edited.status_code == 200
        cancelled = client.post(
            f"/intake/drafts/{draft_id}/cancel",
            headers=headers,
        )
        assert cancelled.json()["status"] == "CANCELLED"


def test_location_is_unverified_without_csv_and_verified_from_csv(tmp_path):
    location = _verified_location("Ward 12", "No water in Ward 12.", tmp_path / "missing.csv")
    assert location["value"] == "Ward 12"
    assert location["verified"] is False
    assert location["status"] == "unverified"

    csv_file = tmp_path / "locations.csv"
    csv_file.write_text("ward,area\nWard 12,North Zone\n", encoding="utf-8")
    verified = _verified_location("Ward 12", "No water in Ward 12.", csv_file)
    assert verified["verified"] is True
    assert verified["match"] == {"ward": "Ward 12", "area": "North Zone"}


def test_locations_csv_matches_english_marathi_and_alias_names():
    locations_file = Path(__file__).resolve().parents[2] / "data" / "locations.csv"

    english = _verified_location("Ambegaon", "Water problem in Ambegaon.", locations_file)
    marathi = _verified_location(
        "अहमदपूर (डी)", "अहमदपूर (डी) येथे पाण्याची समस्या आहे.", locations_file
    )
    alias = _verified_location("Ahmadpur", "Please inspect Ahmadpur.", locations_file)

    assert english["verified"] is True
    assert english["match"]["lgd_code"] == "544642"
    assert marathi["verified"] is True
    assert marathi["match"]["lgd_code"] == "544648"
    assert alias["verified"] is True
    assert alias["match"]["village"] == "Ahmadpur (D)"


def test_locations_csv_leaves_repeated_villages_ambiguous_without_context():
    locations_file = Path(__file__).resolve().parents[2] / "data" / "locations.csv"

    ambiguous = _verified_location("Alegaon", "The road in Alegaon is damaged.", locations_file)
    disambiguated = _verified_location(
        "Alegaon",
        "The road in Alegaon, Kandhar taluka is damaged.",
        locations_file,
    )

    assert ambiguous["verified"] is False
    assert ambiguous["status"] == "ambiguous"
    assert {item["lgd_code"] for item in ambiguous["candidates"]} == {
        "545364",
        "544667",
    }
    assert disambiguated["verified"] is True
    assert disambiguated["match"]["lgd_code"] == "545364"


def test_locations_csv_marks_unrecognized_places_unknown():
    locations_file = Path(__file__).resolve().parents[2] / "data" / "locations.csv"

    unknown = _verified_location(
        "Imaginary Nagar", "Please repair the road in Imaginary Nagar.", locations_file
    )

    assert unknown == {
        "value": "Imaginary Nagar",
        "verified": False,
        "status": "unknown",
    }


def test_cors_allows_only_the_local_frontend_origin(api_factory):
    with api_factory(FakeLLM()) as (client, _engine):
        allowed = client.options(
            "/intake/drafts",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        denied = client.options(
            "/intake/drafts",
            headers={
                "Origin": "https://example.invalid",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in denied.headers


def test_model_categories_are_limited_to_database_candidates():
    agent = IntakeAgent(FakeLLM())
    result = agent.process(
        SOURCE,
        [{"category_id": "CAT-WATER", "category": "Water Supply",
          "subcategory": "No water supply"}],
    )
    assert result["category_id"] == "CAT-WATER"
    assert result["category_candidates"] == [
        {"category_id": "CAT-WATER", "category": "Water Supply",
         "subcategory": "No water supply"}
    ]


def test_intake_never_asks_more_than_three_questions():
    extractions = [
        completed_extraction(next_question=f"Question {index}?")
        for index in range(1, 5)
    ]
    agent = IntakeAgent(FakeLLM(extractions))
    history = []
    for _ in range(4):
        result = agent.process(
            SOURCE,
            [],
            preferred_language="English",
            questions_asked=history,
        )
        history = result["questions_asked"]

    assert len(history) == 3
    assert result["question"] is None


def test_unverified_urgency_is_discarded_and_missing_details_lower_confidence():
    problem = ExtractedProblem(
        category_id="CAT-WATER",
        category_evidence="No water supply in Ward 12",
        description="Water supply is unavailable.",
        description_evidence="No water supply in Ward 12",
        location="Ward 12",
        urgency="critical",
        evidence="No water supply in Ward 12",
        urgency_evidence="tomorrow",
        missing_details=["when it began", "how long it has lasted", "who is affected"],
    )
    result = IntakeAgent(FakeLLM([completed_extraction(problems=[problem])])).process(
        SOURCE,
        [{"category_id": "CAT-WATER", "category": "Water Supply",
          "subcategory": "No water supply"}],
    )

    assert result["urgency"] is None
    assert result["confidence"] < 0.7
    assert result["human_review_required"] is True


def test_model_question_is_limited_to_one_question():
    problem = ExtractedProblem(
        category_id="CAT-WATER",
        category_evidence="No water supply in Ward 12",
        description="Water supply is unavailable.",
        description_evidence="No water supply in Ward 12",
        location="Ward 12",
        missing_details=["when the issue began"],
        evidence="No water supply in Ward 12",
    )
    extraction = completed_extraction(
        problems=[problem],
        next_question="Question one? Question two?",
    )
    result = IntakeAgent(FakeLLM([extraction])).process(
        SOURCE,
        [{"category_id": "CAT-WATER", "category": "Water Supply",
          "subcategory": "No water supply"}],
    )

    assert result["question"].count("?") == 1
