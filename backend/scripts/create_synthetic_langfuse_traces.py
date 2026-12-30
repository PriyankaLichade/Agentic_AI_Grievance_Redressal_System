"""Run three synthetic cases through the API and publish their real traces."""
import argparse
from pathlib import Path

from fastapi.testclient import TestClient
from langfuse import get_client
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import app.main as application
from app.agents.action import MockOutboundAdapter
from app.agents.intake import (
    ExtractedProblem,
    IntakeAgent,
    IntakeExtraction,
    SafetyAssessment,
)
from app.core import config
from app.core.llm import LLMClient
from app.core.memory import get_local_e5_embedder
from app.core.tracing import (
    emit_synthetic_public_trace,
    flush_langfuse,
    has_langfuse_credentials,
)
from app.db.import_data import import_all
from app.db.models import (
    Base,
    Category,
    Department,
    DuplicateAssessment,
    Grievance,
    Incident,
    TicketAccess,
)


_SCENARIOS = (
    "SYNTHETIC_ROUTINE_AUTO_PATH",
    "SYNTHETIC_SENSITIVE_REVIEW",
    "SYNTHETIC_DUPLICATE_ESCALATION",
)
_ROUTINE_TEXT = (
    "The Water Supply pipeline in Ambegaon, Ardhapur, Nanded is leaking beside "
    "the primary school. Since yesterday, water has not reached the village taps. "
    "Please repair the pipeline."
)
_SENSITIVE_TEXT = (
    "A child next door is left alone overnight again and again, knocks on nearby "
    "doors asking for food, and says no adult returns until morning. I am worried "
    "they may be unsafe and request a confidential welfare check."
)
_DUPLICATE_TEXT = (
    "This Storm Drainage request concerns the blocked storm drain in Ambegaon. "
    "After rain, the blocked storm drain overflowed and water covered the road. "
    "Please clear this blocked storm drain."
)
_SYNTHETIC_CATEGORY = "SYNTH-DRAINAGE"


class _SyntheticPipelineLLM:
    model_name = "synthetic-test-fixture"

    def generate_json(self, prompt, response_model, *, system_prompt=None):
        if response_model is not IntakeExtraction:
            raise AssertionError("Unexpected synthetic intake response type.")
        if _ROUTINE_TEXT in prompt:
            problem = ExtractedProblem(
                category_id="C003",
                category_evidence="Water Supply",
                description="Water supply pipeline leak.",
                description_evidence="water has not reached the village taps",
                location="Ambegaon",
                evidence=_ROUTINE_TEXT,
            )
        elif _SENSITIVE_TEXT in prompt:
            problem = ExtractedProblem(
                category_id="C018",
                category_evidence="child next door",
                description="A child may need a welfare check.",
                description_evidence="A child next door is left alone overnight",
                evidence=_SENSITIVE_TEXT,
            )
        elif _DUPLICATE_TEXT in prompt:
            problem = ExtractedProblem(
                category_id=_SYNTHETIC_CATEGORY,
                category_evidence="Storm Drainage",
                description="Blocked storm drain is overflowing.",
                description_evidence="blocked storm drain",
                location="Ambegaon",
                evidence=_DUPLICATE_TEXT,
            )
        else:
            raise AssertionError("Synthetic complaint was not recognized.")
        return IntakeExtraction(
            language="English",
            english_version=problem.description,
            problems=[problem],
            selected_problem_index=0,
        )

    def check_safety(self, text, response_model):
        if response_model is not SafetyAssessment:
            raise AssertionError("Unexpected synthetic safety response type.")
        sensitive_evidence = "A child next door is left alone overnight"
        sensitive = sensitive_evidence in text
        return SafetyAssessment(
            danger_detected=False,
            sensitive_matter_detected=sensitive,
            sensitive_evidence=sensitive_evidence if sensitive else None,
        )


def _seed_temporary_database(database_engine, data_directory: Path) -> None:
    Base.metadata.create_all(database_engine)
    with Session(database_engine) as session:
        import_all(session, data_directory)
        session.add(Department(
            department_id="SYNTH-DEPT",
            department_name="Synthetic Drainage Department",
            data={},
        ))
        session.add(Category(
            category_id=_SYNTHETIC_CATEGORY,
            category="Storm Drainage",
            subcategory="Blocked storm drain",
            department_id="SYNTH-DEPT",
            default_assignee="Synthetic Duty Officer",
            sla_days=3,
            sensitive=False,
            identity_hiding=False,
            default_priority="NORMAL",
            auto_resolution_allowed=False,
            policy_note="Synthetic test data only.",
        ))
        incident = Incident()
        session.add(incident)
        session.flush()
        session.add(Grievance(
            reference_no="SYNTH-BASELINE-001",
            original_text=_DUPLICATE_TEXT,
            language="English",
            category_id=_SYNTHETIC_CATEGORY,
            location={
                "value": "Ambegaon",
                "verified": True,
                "status": "verified",
            },
            status="SUBMITTED",
            sensitive=False,
            identity_hiding=False,
            incident_id=incident.id,
        ))
        session.commit()


def _make_draft(
    client,
    scenario: str,
    text: str,
    expected_category: str | None,
    *,
    require_confidence: bool = True,
):
    response = client.post(
        "/intake/drafts",
        json={"text": text, "language": "English"},
    )
    if response.status_code != 200:
        raise RuntimeError(f"{scenario}: intake returned HTTP {response.status_code}.")

    result = response.json()
    draft = result["draft"]
    if draft["llm_failed"]:
        raise RuntimeError(f"{scenario}: intake model call failed.")
    if expected_category and draft["category_id"] != expected_category:
        raise RuntimeError(
            f"{scenario}: expected category {expected_category}, "
            f"received {draft['category_id']!r}."
        )
    if require_confidence and (
        not isinstance(draft["confidence"], (int, float))
        or draft["confidence"] < config.CONFIDENCE_THRESHOLD
    ):
        raise RuntimeError(f"{scenario}: intake confidence is below policy threshold.")
    return result


def _confirm_case(
    client,
    database_engine,
    scenario: str,
    draft_result: dict,
    *,
    active_scenario: dict[str, str | None],
) -> dict:
    active_scenario["code"] = scenario
    try:
        response = client.post(
            f"/intake/drafts/{draft_result['draft']['draft_id']}/confirm",
            headers={
                "Authorization": f"Bearer {draft_result['access_token']}",
            },
        )
    finally:
        active_scenario["code"] = None

    if response.status_code != 200:
        raise RuntimeError(f"{scenario}: confirmation returned HTTP {response.status_code}.")

    reference_no = response.json()["reference_no"]
    with Session(database_engine) as session:
        grievance = session.scalar(
            select(Grievance).where(Grievance.reference_no == reference_no)
        )
        if grievance is None:
            raise RuntimeError(f"{scenario}: confirmed case was not persisted.")
        access = session.get(TicketAccess, grievance.id)
        duplicate = session.get(DuplicateAssessment, grievance.id)
        return {
            "category_code": grievance.category_id,
            "decision": access.policy_decision,
            "sensitive": grievance.sensitive,
            "location_verified": access.location_verified,
            "duplicate_status": duplicate.status if duplicate else None,
        }


def _check_sensitive_draft(database_engine, draft_result: dict) -> None:
    category_id = draft_result["draft"]["category_id"]
    with Session(database_engine) as session:
        category = session.get(Category, category_id) if category_id else None
    if not (
        (category is not None and category.sensitive)
        or any(
            flag.startswith("SENSITIVE_") or flag.startswith("LLM_SENSITIVE")
            for flag in draft_result["draft"]["safety_flags"]
        )
    ):
        raise RuntimeError(
            "SYNTHETIC_SENSITIVE_REVIEW: the real intake/policy signals "
            "did not mark the draft sensitive."
        )


def _run_real_pipeline(*, fixture_llm: bool) -> list[tuple[str, str, dict]]:
    repository_root = Path(__file__).resolve().parents[2]
    data_directory = repository_root / "data"
    if not has_langfuse_credentials():
        raise RuntimeError("Langfuse credentials are unavailable; no traces were created.")

    llm = None
    if fixture_llm:
        intake_agent = IntakeAgent(_SyntheticPipelineLLM())
    else:
        llm = LLMClient()
        if not (llm.gemini_key or llm.groq_key):
            llm.close()
            raise RuntimeError("No LLM provider is configured; no traces were created.")
        intake_agent = IntakeAgent(llm)

    langfuse_client = get_client()
    try:
        langfuse_client.auth_check()
    except Exception as error:
        llm.close()
        raise RuntimeError(
            f"Langfuse authentication failed ({type(error).__name__})."
        ) from None

    embedder = get_local_e5_embedder(config.MEMORY_EMBEDDING_MODEL)
    database_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _seed_temporary_database(database_engine, data_directory)

    active_scenario: dict[str, str | None] = {"code": None}
    emitted: list[tuple[str, str]] = []
    original_emitter = application.emit_grievance_trace
    original_model_labels = application.configured_model_labels

    def publish_pipeline_trace(stages, *, sensitive: bool):
        scenario = active_scenario["code"]
        if scenario is None:
            return original_emitter(stages, sensitive=sensitive)
        trace_id = emit_synthetic_public_trace(
            scenario,
            stages,
            sensitive=sensitive,
        )
        if trace_id is not None:
            emitted.append((scenario, trace_id))
        return trace_id

    application.emit_grievance_trace = publish_pipeline_trace
    if fixture_llm:
        application.configured_model_labels = lambda: ["synthetic-test-fixture"]
    application.app.state.database_engine = database_engine
    application.app.state.intake_agent = intake_agent
    application.app.state.memory_embedder = embedder
    application.app.state.action_adapter = MockOutboundAdapter()

    try:
        with TestClient(application.app) as client:
            routine_draft = _make_draft(
                client,
                _SCENARIOS[0],
                _ROUTINE_TEXT,
                expected_category="C003",
            )
            sensitive_draft = _make_draft(
                client,
                _SCENARIOS[1],
                _SENSITIVE_TEXT,
                expected_category=None,
                require_confidence=False,
            )
            _check_sensitive_draft(database_engine, sensitive_draft)
            duplicate_draft = _make_draft(
                client,
                _SCENARIOS[2],
                _DUPLICATE_TEXT,
                expected_category=_SYNTHETIC_CATEGORY,
            )
            if not routine_draft["draft"]["location"]["verified"]:
                raise RuntimeError(
                    "SYNTHETIC_ROUTINE_AUTO_PATH: real intake did not verify location."
                )
            if not duplicate_draft["draft"]["location"]["verified"]:
                raise RuntimeError(
                    "SYNTHETIC_DUPLICATE_ESCALATION: real intake did not verify location."
                )

            outputs = []
            for scenario, draft_result in zip(
                _SCENARIOS,
                (routine_draft, sensitive_draft, duplicate_draft),
                strict=True,
            ):
                outcome = _confirm_case(
                    client,
                    database_engine,
                    scenario,
                    draft_result,
                    active_scenario=active_scenario,
                )
                outputs.append((scenario, outcome))

        routine, sensitive, duplicate = (outcome for _, outcome in outputs)
        if routine["decision"] != "AUTO_PATH" or routine["sensitive"]:
            raise RuntimeError(
                "SYNTHETIC_ROUTINE_AUTO_PATH: real policy did not produce an "
                "auto-path routine case."
            )
        if sensitive["decision"] != "HUMAN_REVIEW" or not sensitive["sensitive"]:
            raise RuntimeError(
                "SYNTHETIC_SENSITIVE_REVIEW: real policy did not produce "
                "sensitive human review."
            )
        if (
            duplicate["decision"] != "ROUTE_TO_OFFICER"
            or duplicate["duplicate_status"] not in {"GROUPED", "OFFICER_REVIEW"}
        ):
            raise RuntimeError(
                "SYNTHETIC_DUPLICATE_ESCALATION: real pipeline did not produce "
                "a matched duplicate routed to an officer."
            )
        if len(emitted) != len(_SCENARIOS):
            raise RuntimeError(
                f"Expected {len(_SCENARIOS)} pipeline traces, got {len(emitted)}."
            )
        if not flush_langfuse():
            raise RuntimeError("Langfuse trace flush failed.")
        return [
            (scenario, trace_id, outcome)
            for (scenario, trace_id), (outcome_scenario, outcome)
            in zip(emitted, outputs, strict=True)
            if scenario == outcome_scenario
        ]
    finally:
        application.emit_grievance_trace = original_emitter
        application.configured_model_labels = original_model_labels
        for state_key in (
            "database_engine",
            "intake_agent",
            "memory_embedder",
            "action_adapter",
        ):
            if hasattr(application.app.state, state_key):
                delattr(application.app.state, state_key)
        if llm is not None:
            llm.close()
        database_engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture-llm",
        action="store_true",
        help=(
            "Use deterministic synthetic intake/safety outputs while still "
            "running the real API, policy, duplicate, action, and trace pipeline."
        ),
    )
    args = parser.parse_args()
    try:
        created = _run_real_pipeline(fixture_llm=args.fixture_llm)
    except Exception as error:
        raise SystemExit(
            f"Synthetic pipeline trace creation failed ({type(error).__name__}); "
            "no complaint text or credentials were printed."
        ) from None

    langfuse_client = get_client()
    model_note = (
        "using deterministic synthetic model outputs"
        if args.fixture_llm
        else "using the configured live LLM"
    )
    print(
        f"Created {len(created)} public traces from confirmed API requests "
        f"({model_note}):"
    )
    for scenario, trace_id, outcome in created:
        url = langfuse_client.get_trace_url(trace_id=trace_id)
        print(
            f"{scenario}: decision={outcome['decision']}, "
            f"duplicate_status={outcome['duplicate_status']}, "
            f"trace={url}"
        )


if __name__ == "__main__":
    main()
