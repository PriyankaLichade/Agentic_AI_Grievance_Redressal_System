import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from app.agents.grouping import GroupingAgent, GroupingRequest
from app.db.models import Base, Grievance


def _grievance(reference_no, text, *, sensitive=False):
    return Grievance(
        reference_no=reference_no,
        original_text=text,
        language="English",
        category_id="CAT-WATER",
        location={"value": "Ward 12", "verified": True},
        status="SUBMITTED",
        sensitive=sensitive,
        identity_hiding=sensitive,
    )


def test_exact_match_requires_review_when_incident_time_is_unknown():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        candidate = _grievance(
            "GRV-OLD-001", "No water supply in Ward 12 since morning."
        )
        current = _grievance(
            "GRV-NEW-001", "No water supply in Ward 12 since morning."
        )
        session.add_all([candidate, current])
        session.flush()
        candidate_id = candidate.id
        current_id = current.id

        result = GroupingAgent().process(
            session,
            GroupingRequest.from_grievance(current),
            embedder=None,
            embedding_error="test fallback",
        )

        assert result.status == "OFFICER_REVIEW"
        assert result.match_type == "EXACT"
        assert result.matching_mode == "EXACT_TEXT"
        assert result.human_review_required is True
        assert result.matched_reference == "GRV-OLD-001"
        assert result.complaint_preserved is True
        assert session.get(Grievance, candidate_id) is not None
        assert session.get(Grievance, current_id) is not None
        assert session.scalar(select(func.count()).select_from(Grievance)) == 2


def test_sensitive_complaint_is_excluded_and_preserved():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        current = _grievance(
            "GRV-SENSITIVE-001", "Private complaint needs officer review.",
            sensitive=True,
        )
        session.add(current)
        session.flush()

        result = GroupingAgent().process(
            session,
            GroupingRequest.from_grievance(current),
            embedder=None,
        )

        assert result.status == "EXCLUDED_SENSITIVE"
        assert result.human_review_required is True
        assert result.complaint_preserved is True
        assert session.get(Grievance, current.id) is not None


def test_grouping_rejects_input_that_does_not_match_stored_case():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        current = _grievance("GRV-NEW-002", "Water supply stopped.")
        session.add(current)
        session.flush()
        request = GroupingRequest.from_grievance(current).model_copy(update={
            "original_text": "different text",
        })

        with pytest.raises(ValueError, match="does not match"):
            GroupingAgent().process(session, request, embedder=None)
