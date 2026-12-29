from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agents.retrieval import RetrievalAgent, RetrievalRequest
from app.db.models import Base, CaseMemoryEmbedding, Category, Department


def _category_and_department(session):
    session.add(Department(
        department_id="DEPT-WATER",
        department_name="Water Services",
        data={"guidance": "Inspect the local supply line and record the repair."},
    ))
    session.add(Category(
        category_id="CAT-WATER",
        category="Water supply",
        subcategory="Supply interruption",
        department_id="DEPT-WATER",
        default_assignee="Water Officer",
        sla_days=4,
        sensitive=False,
        identity_hiding=False,
        default_priority="NORMAL",
        auto_resolution_allowed=False,
        policy_note="Inspect the affected public water service.",
    ))
    session.flush()


def test_retrieval_cites_configured_department_and_sla():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        _category_and_department(session)
        result = RetrievalAgent().retrieve(
            session,
            RetrievalRequest(
                complaint_text="Water supply stopped in Ward 12.",
                category_id="CAT-WATER",
            ),
            embedder=None,
        )

    assert result.status == "RETRIEVED"
    assert result.matching_mode == "LEXICAL_FALLBACK"
    assert {item.citation_id for item in result.evidence} == {
        "category:CAT-WATER",
        "department:DEPT-WATER",
    }
    assert {item.code for item in result.recommendations} == {
        "ROUTE_TO_DEPARTMENT",
        "SLA_REFERENCE",
    }


def test_retrieval_returns_relevant_masked_historical_resolution():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        _category_and_department(session)
        session.add(CaseMemoryEmbedding(
            source_type="HISTORY",
            source_id="HIST-WATER-001",
            category_id="CAT-WATER",
            masked_text="Water supply stopped in Ward 12.",
            embedding=[],
            resolution_text="Water service was restored.",
            days_taken=2,
            feedback="Resolved successfully.",
        ))
        session.flush()
        result = RetrievalAgent().retrieve(
            session,
            RetrievalRequest(
                complaint_text="Water supply stopped in Ward 12.",
                category_id="CAT-WATER",
            ),
            embedder=None,
        )

    historical = [item for item in result.evidence if item.source_is_historical]
    assert len(historical) == 1
    assert historical[0].citation_id == "HISTORY:HIST-WATER-001"
    assert "Water service was restored" in historical[0].excerpt
    assert any(item.code == "PAST_RESOLUTION" for item in result.recommendations)


def test_sensitive_retrieval_excludes_historical_cases():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        _category_and_department(session)
        session.add(CaseMemoryEmbedding(
            source_type="HISTORY",
            source_id="HIST-WATER-002",
            category_id="CAT-WATER",
            masked_text="Sensitive complaint text.",
            embedding=[],
            resolution_text="Private result.",
            days_taken=3,
            feedback="",
        ))
        session.flush()
        result = RetrievalAgent().retrieve(
            session,
            RetrievalRequest(
                complaint_text="Sensitive case.",
                category_id="CAT-WATER",
                sensitive=True,
            ),
            embedder=None,
        )

    assert result.matching_mode == "POLICY_ONLY"
    assert all(not item.source_is_historical for item in result.evidence)
    assert result.limitations == [
        "Sensitive complaints are excluded from historical case retrieval."
    ]
