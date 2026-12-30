from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.core.assignment_engine import assign_grievance
from app.db.models import (
    ActionExecution,
    AssignmentHistory,
    Base,
    CaseAssignment,
    Category,
    Department,
    Grievance,
    OfficerProfile,
)


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def add_department(session, department_id="DEPT-WATER"):
    department = Department(
        department_id=department_id,
        department_name="Invented Water Department",
        data={},
    )
    session.add(department)
    session.flush()
    return department


def add_category(session, department_id="DEPT-WATER"):
    category = Category(
        category_id="CAT-WATER",
        category="Invented water category",
        subcategory="Water outage",
        department_id=department_id,
        default_assignee="Legacy default assignee",
        sla_days=5,
        sensitive=False,
        identity_hiding=False,
        default_priority="HIGH",
        auto_resolution_allowed=True,
    )
    session.add(category)
    session.flush()
    return category


def add_grievance(session, *, sensitive=False, reference="GRV-ASSIGN"):
    grievance = Grievance(
        reference_no=reference,
        original_text="Invented complaint",
        category_id="CAT-WATER",
        status="SUBMITTED",
        sensitive=sensitive,
        identity_hiding=sensitive,
    )
    session.add(grievance)
    session.flush()
    return grievance


def add_officer(
    session,
    department_id,
    username,
    *,
    available=True,
    active=True,
):
    profile = OfficerProfile(
        username=username,
        display_name=username,
        department_id=department_id,
        is_available=available,
        is_active=active,
        is_mock=True,
    )
    session.add(profile)
    session.flush()
    return profile


def policy(department_id="DEPT-WATER", urgent=False):
    return {
        "decision": "AUTO_PATH",
        "department_id": department_id,
        "assignee": "Legacy default assignee",
        "sla_days": 5,
        "urgent_alert": urgent,
        "reason": "Policy routing.",
        "sensitive": False,
    }


def test_correct_department_selection_uses_policy_department(db):
    category_department = add_department(db, "DEPT-CATEGORY")
    policy_department = add_department(db, "DEPT-POLICY")
    category = add_category(db, category_department.department_id)
    grievance = add_grievance(db)
    add_officer(db, policy_department.department_id, "policy-officer")
    db.commit()

    assignment = assign_grievance(
        db,
        grievance,
        category,
        policy(policy_department.department_id),
    )

    assert assignment.department_id == policy_department.department_id
    assert assignment.assignee == "policy-officer"
    assert assignment.revision == 1
    history = db.scalar(select(AssignmentHistory))
    assert history.department_id == policy_department.department_id
    assert history.officer_username == "policy-officer"
    assert history.assignment_type == "AUTO"


def test_available_officer_selection_uses_deterministic_workload(db):
    department = add_department(db)
    category = add_category(db)
    grievance = add_grievance(db)
    add_officer(db, department.department_id, "alpha-officer")
    add_officer(db, department.department_id, "beta-officer")
    add_officer(db, department.department_id, "unavailable-officer", available=False)
    add_officer(db, department.department_id, "inactive-officer", active=False)
    db.commit()

    assignment = assign_grievance(
        db,
        grievance,
        category,
        policy(),
        workload_provider=lambda _session: {
            "alpha-officer": 4,
            "beta-officer": 1,
            "unavailable-officer": 0,
            "inactive-officer": 0,
        },
    )

    assert assignment.assignee == "beta-officer"
    assert assignment.department_id == department.department_id


def test_workload_unavailable_falls_back_to_username_order(db, caplog):
    department = add_department(db)
    category = add_category(db)
    grievance = add_grievance(db)
    add_officer(db, department.department_id, "zeta-officer")
    add_officer(db, department.department_id, "alpha-officer")
    db.commit()

    def unavailable(_session):
        raise RuntimeError("workload unavailable")

    assignment = assign_grievance(
        db,
        grievance,
        category,
        policy(),
        workload_provider=unavailable,
    )

    assert assignment.assignee == "alpha-officer"
    assert "falling back to username order" in caplog.text


def test_no_available_officer_assigns_department_only(db):
    department = add_department(db)
    category = add_category(db)
    grievance = add_grievance(db)
    add_officer(db, department.department_id, "unavailable", available=False)
    db.commit()

    assignment = assign_grievance(
        db,
        grievance,
        category,
        policy(),
    )

    assert assignment.department_id == department.department_id
    assert assignment.assignee is None
    history = db.scalar(select(AssignmentHistory))
    assert history.officer_username is None
    assert "no active available officer" in history.reason


def test_duplicate_execution_does_not_duplicate_assignment_or_history(db):
    department = add_department(db)
    category = add_category(db)
    grievance = add_grievance(db)
    add_officer(db, department.department_id, "available-officer")
    db.commit()

    first = assign_grievance(db, grievance, category, policy())
    second = assign_grievance(db, grievance, category, policy())

    assert first is second
    assert db.scalar(select(CaseAssignment)) is first
    assert db.scalar(select(AssignmentHistory)) is not None
    assert len(db.scalars(select(AssignmentHistory)).all()) == 1
    assert len(db.scalars(select(ActionExecution)).all()) == 1


def test_sensitive_automatic_assignment_disables_officer_selection(db):
    department = add_department(db)
    category = add_category(db)
    grievance = add_grievance(db, sensitive=True)
    add_officer(db, department.department_id, "available-officer")
    db.commit()

    sensitive_policy = policy()
    sensitive_policy["decision"] = "HUMAN_REVIEW"
    sensitive_policy["sensitive"] = True
    assignment = assign_grievance(
        db,
        grievance,
        category,
        sensitive_policy,
    )

    assert assignment.department_id == department.department_id
    assert assignment.assignee is None
    history = db.scalar(select(AssignmentHistory))
    assert history.officer_username is None
    assert "Sensitive grievance requires human review" in history.reason
    action = db.scalar(select(ActionExecution))
    assert action.result["sensitive_department_only"] is True


def test_manual_assignment_records_history_and_uses_existing_assignee(db):
    department = add_department(db)
    category = add_category(db)
    grievance = add_grievance(db)
    db.commit()

    assignment = assign_grievance(
        db,
        grievance,
        category,
        {},
        assignment_type="MANUAL",
        actor="SUPERVISOR",
        reason="Supervisor reassigned the case.",
        requested_department_id=department.department_id,
        requested_assignee="manual-officer",
    )

    assert assignment.assignee == "manual-officer"
    history = db.scalar(select(AssignmentHistory))
    assert history.assignment_type == "MANUAL"
    assert history.assigned_by == "SUPERVISOR"
    assert history.reason == "Supervisor reassigned the case."


def test_manual_reassignment_exact_repeat_is_idempotent(db):
    department = add_department(db)
    category = add_category(db)
    grievance = add_grievance(db)
    db.commit()

    first = assign_grievance(
        db,
        grievance,
        category,
        {},
        assignment_type="MANUAL",
        actor="SUPERVISOR",
        reason="Supervisor reassigned the case.",
        requested_department_id=department.department_id,
        requested_assignee="manual-officer",
    )
    second = assign_grievance(
        db,
        grievance,
        category,
        {},
        assignment_type="MANUAL",
        actor="SUPERVISOR",
        reason="Supervisor reassigned the case.",
        requested_department_id=department.department_id,
        requested_assignee="manual-officer",
    )

    assert first is second
    assert len(db.scalars(select(AssignmentHistory)).all()) == 1
    assert len(db.scalars(select(ActionExecution)).all()) == 1
