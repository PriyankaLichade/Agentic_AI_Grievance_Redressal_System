import asyncio
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents.intake import (
    ExtractedProblem,
    IntakeExtraction,
    SafetyAssessment,
    UnderstandingAgent,
    UnderstandingRequest,
    _field_question,
    _verified_location,
)
from app.core.intake_catalog import (
    category_requirements,
    intake_field_definitions,
    validate_intake_answers,
)
from app.core.stt import (
    GroqWhisperTranscriber,
    SpeechServiceUnavailable,
    Transcription,
)
from app.db.models import AuditLog, Base
from app.main import app


FIXTURE = Path(__file__).parent / "fixtures" / "conversational_intake_cases.json"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def test_multilingual_evaluation_fixture_has_ten_cases_per_language():
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert len(cases) == 30
    assert {language: sum(case["language"] == language for case in cases)
            for language in ("mr", "hi", "en")} == {
                "mr": 10,
                "hi": 10,
                "en": 10,
            }
    all_tags = {tag for case in cases for tag in case["tags"]}
    assert {"romanised", "mixed_language", "sensitive", "multiple_issues",
            "ambiguous_location", "unclear_voice", "critical_urgency"} <= all_tags


def test_required_v4_fields_need_valid_type_and_source_evidence():
    required = category_requirements()["C001"]
    assert required
    definitions = intake_field_definitions()
    values = {
        "landmark": "bus stand",
        "access_blocked": True,
        "days_seen": 2,
    }
    evidence = {
        "landmark": "near the bus stand",
        "access_blocked": "access is blocked",
        "days_seen": "for two days",
    }
    source = "The road is near the bus stand. Access is blocked for two days."
    answers, missing = validate_intake_answers("C001", values, evidence, source)
    assert missing == []
    assert answers == {key: values[key] for key in required}

    invalid = dict(values, access_blocked="yes", days_seen=0)
    invalid_evidence = dict(evidence, landmark="invented landmark")
    answers, missing = validate_intake_answers(
        "C001", invalid, invalid_evidence, source
    )
    assert answers == {}
    assert set(missing) == set(required)
    assert definitions["days_seen"]["constraint"] == "1..365"


def test_location_catalog_marks_repeated_locality_as_ambiguous():
    location_file = DATA_DIR / "locations.csv"
    result = _verified_location(
        "Alegaon",
        "Please inspect Alegaon; I am not sure which taluka it belongs to.",
        location_file,
    )
    assert result["verified"] is False
    assert result["status"] == "ambiguous"
    assert len(result["candidates"]) > 1


class FixtureLLM:
    def __init__(self, extraction):
        self.extraction = extraction
        self.prompts = []

    def generate_json(self, prompt, response_model):
        assert response_model is IntakeExtraction
        self.prompts.append(prompt)
        return self.extraction

    def check_safety(self, _text, response_model):
        assert response_model is SafetyAssessment
        return SafetyAssessment(danger_detected=False)


def test_field_question_stops_after_two_attempts_without_validating_unknown_answer():
    source = "The road is damaged near the bus stand."
    problem = ExtractedProblem(
        category_id="C001",
        category_ids=["C001"],
        description="A road is damaged.",
        location="bus stand",
        evidence=source,
    )
    extraction = IntakeExtraction(
        language="English",
        english_version=source,
        problems=[problem],
        selected_problem_index=0,
        next_question="Is access to the road blocked by the pothole?",
    )
    category = {
        "category_id": "C001",
        "category": "Roads and Infrastructure",
        "subcategory": "Potholes / damaged roads",
        "required_fields": "|".join(category_requirements()["C001"]),
        "field_definitions": json.dumps(intake_field_definitions()),
    }
    agent = UnderstandingAgent(FixtureLLM(extraction))
    first_question = agent.process_structured(UnderstandingRequest(
        raw_text=source, categories=[category]
    ))
    assert first_question.question_field == "landmark"
    assert first_question.question == (
        "What is the nearest public landmark to this issue?"
    )

    next_question = agent.process_structured(UnderstandingRequest(
        raw_text=source,
        categories=[category],
        field_attempts={"landmark": 2},
    ))
    assert next_question.question_field == "access_blocked"
    assert next_question.question == "Is access blocked?"

    after_three_questions = agent.process_structured(UnderstandingRequest(
        raw_text=source,
        categories=[category],
        questions_asked=["First question", "Second question", "Third question"],
        field_attempts={"landmark": 2},
    ))
    assert after_three_questions.question_field == "access_blocked"
    assert after_three_questions.question == "Is access blocked?"

    result = agent.process_structured(UnderstandingRequest(
        raw_text=source,
        categories=[category],
        field_attempts={
            field_id: 2 for field_id in category_requirements()["C001"]
        },
    ))
    assert result.missing_details
    assert result.question is None
    assert result.question_field is None
    assert result.status == "collecting"


def test_required_field_questions_follow_selected_language():
    assert "कौन-सा है" in _field_question("landmark", "Hindi")
    assert "कोणती आहे" in _field_question("landmark", "Marathi")
    assert _field_question("landmark", "mixed").startswith("Is samasya")


def test_llm_category_prompt_deduplicates_v4_field_definitions():
    category_file = next(DATA_DIR.glob("grievance_category_master*.csv"))
    definitions = intake_field_definitions()
    with category_file.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    categories = []
    for row in rows:
        required_fields = [
            field_id.strip()
            for field_id in row["required_fields"].split("|")
            if field_id.strip()
        ]
        categories.append({
            "category_id": row["category_id"],
            "category": row["category"],
            "subcategory": row["subcategory"],
            "required_fields": "|".join(required_fields),
            "field_definitions": json.dumps(
                [definitions[field_id] for field_id in required_fields],
                ensure_ascii=False,
            ),
        })

    text = "A pothole has formed on the road near the bus stand."
    llm = FixtureLLM(IntakeExtraction())
    agent = UnderstandingAgent(llm)
    agent._extract_node({
        "text": text,
        "conversation": [],
        "preferred_language": "English",
        "categories": categories,
        "extraction": None,
        "extraction_failed": False,
        "safety_flags": [],
        "safety_failed": False,
    })

    prompt = llm.prompts[0]
    assert "Required field definitions:" in prompt
    assert "field_definitions" not in prompt
    assert all(row["category_id"] in prompt for row in rows)
    assert len(prompt.encode("utf-8")) < len(
        json.dumps(categories, ensure_ascii=False).encode("utf-8")
    )


class StubTranscriber:
    async def transcribe(
        self, audio, *, filename, content_type, language=None
    ):
        assert audio == b"recorded audio"
        assert filename == "complaint.webm"
        assert content_type == "audio/webm"
        assert language == "mr"
        return Transcription("पाणीपुरवठा बंद आहे", "marathi", None)


def test_voice_endpoint_uses_injected_transcriber_and_reports_missing_configuration(
    monkeypatch,
):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    app.state.database_engine = engine
    app.state.speech_transcriber = StubTranscriber()
    app.state.intake_agent = SimpleNamespace(llm=object())
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/intake/voice",
                data={"language": "mr"},
                files={"file": ("complaint.webm", b"recorded audio", "audio/webm")},
            )
            monkeypatch.delenv("GROQ_API_KEY", raising=False)
            del app.state.speech_transcriber
            unavailable = client.post(
                "/api/intake/voice",
                files={"file": ("complaint.webm", b"recorded audio", "audio/webm")},
            )
            app.state.speech_transcriber = StubTranscriber()
        assert response.status_code == 200
        assert response.json() == {
            "transcript": "पाणीपुरवठा बंद आहे",
            "language": "marathi",
            "confidence": None,
        }
        assert unavailable.status_code == 503
        assert "not configured" in unavailable.json()["detail"]
        with Session(engine) as session:
            audit = session.scalar(
                select(AuditLog).where(AuditLog.action == "VOICE_TRANSCRIBED")
            )
            assert audit is not None
            assert "recorded audio" not in audit.reasoning
    finally:
        for state_key in ("database_engine", "speech_transcriber", "intake_agent"):
            if hasattr(app.state, state_key):
                delattr(app.state, state_key)
        engine.dispose()


def test_groq_transcriber_requires_configured_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    transcriber = GroqWhisperTranscriber()
    with pytest.raises(SpeechServiceUnavailable, match="not configured"):
        asyncio.run(transcriber.transcribe(
            b"audio",
            filename="complaint.webm",
            content_type="audio/webm",
        ))


def test_groq_transcriber_sends_language_hint_and_does_not_invent_confidence(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-token")

    def handler(request):
        assert request.url.path.endswith("/audio/transcriptions")
        body = request.content.decode("latin-1")
        assert "name=\"language\"" in body
        assert "name=\"model\"" in body
        return httpx.Response(
            200,
            json={"text": "पाणी बंद आहे", "language": "marathi"},
        )

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:
            return await GroqWhisperTranscriber(
                http_client=client
            ).transcribe(
                b"audio",
                filename="complaint.webm",
                content_type="audio/webm",
                language="mr",
            )

    result = asyncio.run(run())
    assert result.text == "पाणी बंद आहे"
    assert result.language == "marathi"
    assert result.confidence is None
