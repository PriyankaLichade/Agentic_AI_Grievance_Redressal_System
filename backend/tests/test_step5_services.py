import hashlib
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session

from app.core.memory import embed_texts_cached, search_case_memory
from app.core.sla import run_sla_monitor
from app.db.models import (
    Base,
    CaseMemoryEmbedding,
    CaseAssignment,
    Category,
    Department,
    Grievance,
    History,
    Incident,
    MemoryIndexState,
    RecurrenceSignal,
    SlaAlert,
    TextEmbeddingCache,
)
from app.db.reindex_memory import ensure_history_index_current, reindex_history


class FakeEmbedder:
    model_name = "test/fake-e5"

    def embed_query(self, _text):
        return [1.0, 0.0]

    def embed_passages(self, texts):
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Department(
            department_id="DEPT",
            department_name="Invented Department",
            data={},
        ))
        session.add(Category(
            category_id="CAT",
            category="Invented category",
            subcategory="Invented subcategory",
            department_id="DEPT",
            default_assignee="Invented Officer",
            sla_days=5,
            sensitive=False,
            identity_hiding=False,
            default_priority="NORMAL",
            auto_resolution_allowed=True,
        ))
        session.flush()
        yield session
    engine.dispose()


def test_history_reindex_masks_pii_and_never_indexes_sensitive_cases(db):
    today = date.today()
    db.add_all([
        History(
            grievance_id="HIST-1",
            complaint_text="Water outage at Ward 9; call 9876543210",
            category_id="CAT",
            submission_date=today - timedelta(days=5),
            resolution_date=today,
            status="RESOLVED",
            sensitive=False,
            identity_hiding=False,
            data={
                "resolution_text": "Repair completed; email officer@example.org",
                "citizen_feedback": "Helpful",
            },
        ),
        History(
            grievance_id="HIST-SECRET",
            complaint_text="Sensitive private health report",
            category_id="CAT",
            submission_date=today - timedelta(days=2),
            resolution_date=today,
            status="RESOLVED",
            sensitive=True,
            identity_hiding=True,
            data={"resolution_text": "Restricted"},
        ),
        History(
            grievance_id="HIST-IDENTITY",
            complaint_text="Identity-hidden water complaint",
            category_id="CAT",
            submission_date=today - timedelta(days=3),
            resolution_date=today,
            status="RESOLVED",
            sensitive=False,
            identity_hiding=True,
            data={"resolution_text": "Identity-hidden resolution"},
        ),
    ])
    db.commit()

    indexed = reindex_history(db, FakeEmbedder())
    result = search_case_memory(
        db,
        "Water outage at Ward 9; call 9123456789",
        "CAT",
        embedder=FakeEmbedder(),
        minimum_score=0.1,
    )

    assert indexed == 1
    assert len(result) == 1
    assert result[0]["case_id"] == "HIST-1"
    assert result[0]["days_taken"] == 5
    assert result[0]["feedback"] == "Helpful"
    assert "[REDACTED_EMAIL]" in result[0]["resolution"]
    stored = db.scalar(select(CaseMemoryEmbedding))
    assert "9876543210" not in stored.masked_text
    assert "[REDACTED_PHONE]" in stored.masked_text
    assert "HIST-SECRET" not in str(result)
    assert "HIST-IDENTITY" not in str(result)
    assert db.scalar(
        select(CaseMemoryEmbedding).where(
            CaseMemoryEmbedding.source_id == "HIST-IDENTITY"
        )
    ) is None


def test_memory_embeddings_and_results_mask_names_and_residential_addresses(db):
    class RecordingEmbedder(FakeEmbedder):
        def __init__(self):
            self.passages = []
            self.queries = []

        def embed_query(self, text):
            self.queries.append(text)
            return super().embed_query(text)

        def embed_passages(self, texts):
            self.passages.extend(texts)
            return super().embed_passages(texts)

    today = date.today()
    embedder = RecordingEmbedder()
    complaint = (
        "Water outage in Ward 9. My name is Priya Sharma; "
        "my home address is 42 Cedar Road. Call 9876543210."
    )
    db.add(History(
        grievance_id="HIST-PII",
        complaint_text=complaint,
        category_id="CAT",
        submission_date=today - timedelta(days=2),
        resolution_date=today,
        status="RESOLVED",
        sensitive=False,
        identity_hiding=False,
        data={
            "resolution_text": (
                "Repair completed for my home address at 42 Cedar Road; "
                "email priya@example.org; call 9876543210."
            ),
            "citizen_feedback": "My name is Priya Sharma; thank you.",
        },
    ))
    db.commit()

    reindex_history(db, embedder)
    result = search_case_memory(
        db,
        complaint,
        "CAT",
        embedder=FakeEmbedder(),
        minimum_score=0.1,
    )

    assert len(result) == 1
    stored = db.scalar(
        select(CaseMemoryEmbedding).where(
            CaseMemoryEmbedding.source_id == "HIST-PII"
        )
    )
    assert stored is not None
    assert all(
        sensitive_value not in stored.masked_text
        for sensitive_value in ("Priya Sharma", "42 Cedar Road", "9876543210")
    )
    assert "Ward 9" in stored.masked_text
    assert "[REDACTED_NAME]" in stored.masked_text
    assert "[REDACTED_ADDRESS]" in stored.masked_text
    assert "Priya Sharma" not in stored.feedback
    assert "42 Cedar Road" not in stored.resolution_text
    assert "9876543210" not in stored.resolution_text
    assert all(
        sensitive_value not in " ".join(embedder.passages)
        for sensitive_value in ("Priya Sharma", "42 Cedar Road", "9876543210")
    )
    assert all(
        sensitive_value not in " ".join(embedder.queries)
        for sensitive_value in ("Priya Sharma", "42 Cedar Road", "9876543210")
    )
    assert all(
        sensitive_value not in str(result)
        for sensitive_value in (
            "Priya Sharma",
            "42 Cedar Road",
            "9876543210",
            "priya@example.org",
        )
    )


def test_case_memory_returns_top_five_and_no_match_below_threshold(db):
    today = date.today()
    db.add_all([
        History(
            grievance_id=f"HIST-{index}",
            complaint_text="Water supply outage in Ward 9",
            category_id="CAT",
            submission_date=today - timedelta(days=3),
            resolution_date=today,
            status="RESOLVED",
            sensitive=False,
            identity_hiding=False,
            data={},
        )
        for index in range(6)
    ])
    db.add(History(
        grievance_id="HIST-HIDDEN",
        complaint_text="Water supply outage in Ward 9",
        category_id="CAT",
        submission_date=today - timedelta(days=3),
        resolution_date=today,
        status="RESOLVED",
        sensitive=False,
        identity_hiding=True,
        data={},
    ))
    db.add_all([
        CaseMemoryEmbedding(
            source_type="history",
            source_id=f"HIST-{index}",
            category_id="CAT",
            masked_text="Water supply outage in Ward 9",
            embedding=[1.0, 0.0],
            resolution_text="Water service restored.",
            days_taken=2,
            feedback="Resolved",
        )
        for index in range(6)
    ])
    db.add(CaseMemoryEmbedding(
        source_type="history",
        source_id="HIST-HIDDEN",
        category_id="CAT",
        masked_text="Water supply outage in Ward 9",
        embedding=[1.0, 0.0],
        resolution_text="Identity-hidden resolution.",
        days_taken=2,
        feedback="Identity-hidden feedback.",
    ))
    db.commit()

    matches = search_case_memory(
        db,
        "Water supply outage in Ward 9",
        "CAT",
        embedder=FakeEmbedder(),
        limit=5,
        minimum_score=0.5,
    )
    weak_matches = search_case_memory(
        db,
        "Unrelated traffic signal malfunction",
        "CAT",
        embedder=FakeEmbedder(),
        minimum_score=0.95,
    )
    fallback_matches = search_case_memory(
        db,
        "Water supply outage in Ward 9",
        "CAT",
        embedder=None,
        limit=10,
        minimum_score=0.5,
    )

    assert len(matches) == 5
    assert all(match["case_id"] != "HIST-HIDDEN" for match in matches)
    assert all(match["case_id"] != "HIST-HIDDEN" for match in fallback_matches)
    assert matches[0]["why_matched"].startswith("Same category")
    assert weak_matches == []


def test_case_memory_lexical_fallback_is_explicit_and_returns_suggestions(db):
    today = date.today()
    db.add(History(
        grievance_id="HIST-FALLBACK",
        complaint_text="Water service is unavailable in Ward 9",
        category_id="CAT",
        submission_date=today - timedelta(days=2),
        resolution_date=today,
        status="RESOLVED",
        sensitive=False,
        identity_hiding=False,
        data={},
    ))
    db.add(CaseMemoryEmbedding(
        source_type="history",
        source_id="HIST-FALLBACK",
        category_id="CAT",
        masked_text="Water service is unavailable in Ward 9",
        embedding=[1.0, 0.0],
        resolution_text="The water service was restored.",
        days_taken=1,
        feedback="Resolved",
    ))
    db.commit()

    results = search_case_memory(
        db,
        "Water service unavailable in Ward 9",
        "CAT",
        embedder=None,
        minimum_score=0.2,
    )

    assert results[0]["matching_mode"] == "LEXICAL_FALLBACK"
    assert results[0]["model_name"] is None
    assert "LEXICAL FALLBACK" in results[0]["why_matched"]


def test_embedding_cache_uses_model_and_query_passage_prefix(db):
    class CountingEmbedder(FakeEmbedder):
        query_calls = 0
        passage_calls = 0

        def embed_query(self, text):
            self.query_calls += 1
            return super().embed_query(text)

        def embed_passages(self, texts):
            self.passage_calls += 1
            return super().embed_passages(texts)

    embedder = CountingEmbedder()
    for _ in range(2):
        embed_texts_cached(
            db, ["Ward 9 water outage"], prefix="query", embedder=embedder
        )
        embed_texts_cached(
            db, ["Ward 9 water outage"], prefix="passage", embedder=embedder
        )

    cache_rows = db.scalars(select(TextEmbeddingCache)).all()
    assert embedder.query_calls == 1
    assert embedder.passage_calls == 1
    assert {row.prefix for row in cache_rows} == {"query", "passage"}
    assert all(row.model_name == "test/fake-e5" for row in cache_rows)


def test_model_change_reindexes_history_and_updates_model_metadata(db):
    today = date.today()
    db.add(History(
        grievance_id="HIST-MODEL",
        complaint_text="Water outage at Ward 9",
        category_id="CAT",
        submission_date=today - timedelta(days=2),
        resolution_date=today,
        status="RESOLVED",
        sensitive=False,
        identity_hiding=False,
        data={},
    ))
    db.commit()
    first_model = FakeEmbedder()
    reindex_history(db, first_model)

    class NewModel(FakeEmbedder):
        model_name = "test/changed-e5"

        def embed_passages(self, texts):
            return [[0.0, 1.0] for _ in texts]

    second_model = NewModel()
    assert ensure_history_index_current(db, second_model) is True

    state = db.get(MemoryIndexState, 1)
    vector = db.scalar(select(CaseMemoryEmbedding)).embedding
    assert state.model_name == "test/changed-e5|pii-mask-v3"
    assert vector == [0.0, 1.0]
    assert ensure_history_index_current(db, second_model) is False


def test_masking_policy_change_invalidates_existing_history_index(db):
    today = date.today()
    legacy_text = "Water outage; call 9876543210"
    legacy_hash = hashlib.sha256(legacy_text.encode("utf-8")).hexdigest()
    db.add(History(
        grievance_id="HIST-MASK-VERSION",
        complaint_text=legacy_text,
        category_id="CAT",
        submission_date=today - timedelta(days=2),
        resolution_date=today,
        status="RESOLVED",
        sensitive=False,
        identity_hiding=False,
        data={},
    ))
    db.add(MemoryIndexState(id=1, model_name="test/fake-e5"))
    db.add(TextEmbeddingCache(
        model_name="test/fake-e5",
        prefix="query",
        text_hash=legacy_hash,
        embedding=[1.0, 0.0],
    ))
    db.commit()

    assert ensure_history_index_current(db, FakeEmbedder()) is True
    state = db.get(MemoryIndexState, 1)
    assert state.model_name == "test/fake-e5|pii-mask-v3"
    assert db.scalar(
        select(TextEmbeddingCache).where(
            TextEmbeddingCache.text_hash == legacy_hash
        )
    ) is None
    stored = db.scalar(select(CaseMemoryEmbedding))
    assert "[REDACTED_PHONE]" in stored.masked_text


def test_sla_monitor_uses_p80_elapsed_time_load_and_one_alert_per_stage(db):
    today = date.today()
    now = datetime.now(timezone.utc)
    for index, days in enumerate((1, 2, 3, 10)):
        db.add(History(
            grievance_id=f"HIST-SLA-{index}",
            complaint_text="Invented resolved case",
            category_id="CAT",
            submission_date=today - timedelta(days=days),
            resolution_date=today,
            status="RESOLVED",
            sensitive=False,
            identity_hiding=False,
            data={},
        ))

    incident = Incident(created_at=now - timedelta(days=9))
    db.add(incident)
    db.flush()
    case = Grievance(
        reference_no="SLA-AT-RISK",
        original_text="Invented complaint",
        category_id="CAT",
        location={"value": "Ward 9", "verified": True},
        status="ASSIGNED",
        sensitive=False,
        identity_hiding=False,
        incident_id=incident.id,
        created_at=now - timedelta(days=9),
    )
    db.add(case)
    db.commit()
    db.add(CaseAssignment(
        grievance_id=case.id,
        department_id="DEPT",
        assignee="Invented Officer",
        priority="NORMAL",
        sentiment="neutral",
        policy_reason="Invented assignment",
        sla_days=5,
    ))
    db.commit()

    result = run_sla_monitor(db, now=now)
    alert = db.scalar(select(SlaAlert))

    assert result["alerts_created"] == 1
    assert alert.risk_state == "AT_RISK"
    assert alert.historical_sample_size == 4
    assert alert.expected_days > 10
    assert alert.officer_load == 1

    later = now + timedelta(days=2)
    second = run_sla_monitor(db, now=later)
    alerts = db.scalars(select(SlaAlert)).all()
    assert second["alerts_created"] == 0
    assert len(alerts) == 1
    assert alerts[0].risk_state == "BREACHED"


def test_recurrence_counts_distinct_incidents_not_duplicate_references(db):
    now = datetime.now(timezone.utc)
    shared_incident = Incident(created_at=now)
    separate_incidents = [Incident(created_at=now) for _ in range(2)]
    db.add_all([shared_incident, *separate_incidents])
    db.flush()
    db.add_all([
        Grievance(
            reference_no="DUP-1",
            original_text="Same issue",
            category_id="CAT",
            location={"value": "Ward 9", "verified": True},
            status="SUBMITTED",
            sensitive=False,
            incident_id=shared_incident.id,
            created_at=now,
        ),
        Grievance(
            reference_no="DUP-2",
            original_text="Same issue",
            category_id="CAT",
            location={"value": "Ward 9", "verified": True},
            status="SUBMITTED",
            sensitive=False,
            incident_id=shared_incident.id,
            created_at=now,
        ),
        *[
            Grievance(
                reference_no=f"REC-{index}",
                original_text=f"Separate recurring incident {index}",
                category_id="CAT",
                location={"value": "Ward 9", "verified": True},
                status="SUBMITTED",
                sensitive=False,
                incident_id=separate_incidents[index].id,
                created_at=now,
            )
            for index in range(2)
        ],
    ])
    db.commit()

    result = run_sla_monitor(db, now=now)
    signals = db.scalars(select(RecurrenceSignal)).all()

    assert result["recurrence_signals"] == 1
    assert len(signals) == 1
    assert signals[0].case_count == 4
    assert signals[0].incident_count == 3


def test_additive_schema_upgrade_keeps_existing_grievance_rows(tmp_path):
    database = tmp_path / "upgrade.sqlite"
    engine = create_engine(f"sqlite:///{database}")
    Grievance.__table__.create(engine)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO grievances "
                "(reference_no, original_text, language, category_id, location, status, "
                "sensitive, identity_hiding, incident_id, closed_by, created_at) "
                "VALUES ('KEEP-ME', 'Invented existing complaint', '', NULL, '{}', "
                "'SUBMITTED', 0, 0, NULL, NULL, '2026-01-01 00:00:00')"
            )
        )

    Base.metadata.create_all(engine)
    with Session(engine) as session:
        existing = session.scalar(
            select(Grievance).where(Grievance.reference_no == "KEEP-ME")
        )
        assert existing is not None
        assert existing.original_text == "Invented existing complaint"
    assert inspect(engine).has_table("case_memory_embeddings")
    assert inspect(engine).has_table("duplicate_assessments")
    assert inspect(engine).has_table("sla_alerts")
    engine.dispose()
