import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.auth import (
    CitizenLoginRequest,
    CitizenRegisterRequest,
    citizen_login,
    citizen_logout,
    citizen_me,
    citizen_register,
    current_citizen,
)
from app.api.complaints import get_my_complaint, list_my_complaints
from app.db.models import Base, CitizenComplaintOwnership, Grievance


@pytest.fixture
def db_session():
    test_engine = create_engine("sqlite://")
    Base.metadata.create_all(test_engine)
    with Session(test_engine) as session:
        yield session
    test_engine.dispose()


def _register(db, email, password):
    return citizen_register(
        CitizenRegisterRequest(email=email, password=password), db
    )


def _login(db, email, password):
    return citizen_login(CitizenLoginRequest(email=email, password=password), db)


def test_citizen_register_login_me_and_logout(db_session):
    user = _register(
        db_session, "Citizen@Example.org", "long-enough-citizen-passphrase"
    )
    assert user.email == "citizen@example.org"
    assert user.password_hash != "long-enough-citizen-passphrase"

    with pytest.raises(HTTPException) as duplicate:
        _register(db_session, "citizen@example.org", "another-long-passphrase")
    assert duplicate.value.status_code == 409

    with pytest.raises(HTTPException) as bad_login:
        _login(db_session, "citizen@example.org", "incorrect-password")
    assert bad_login.value.status_code == 401

    login = _login(db_session, "CITIZEN@example.org", "long-enough-citizen-passphrase")
    token = login["access_token"]
    assert login["token_type"] == "bearer"
    assert citizen_me(current_citizen(f"Bearer {token}", db_session)).email == user.email

    assert citizen_logout(f"Bearer {token}", user, db_session)["status"] == "logged_out"
    with pytest.raises(HTTPException) as expired_session:
        current_citizen(f"Bearer {token}", db_session)
    assert expired_session.value.status_code == 401


def test_citizen_history_is_scoped_to_authenticated_owner(db_session):
    first = _register(db_session, "first@example.org", "long-enough-first-password")
    second = _register(db_session, "second@example.org", "long-enough-second-password")
    complaint = Grievance(
        reference_no="GRV-OWNED-001",
        original_text="Water supply issue in Ward 4",
        language="English",
        category_id=None,
        location={},
        status="SUBMITTED",
        sensitive=False,
        identity_hiding=False,
    )
    db_session.add(complaint)
    db_session.flush()
    db_session.add(CitizenComplaintOwnership(
        grievance_id=complaint.id,
        user_id=first.id,
    ))
    db_session.flush()

    first_rows = list_my_complaints(first, db_session)
    second_rows = list_my_complaints(second, db_session)
    assert [row["reference_no"] for row in first_rows] == ["GRV-OWNED-001"]
    assert second_rows == []
    assert get_my_complaint("GRV-OWNED-001", first, db_session)["status"] == "SUBMITTED"
    with pytest.raises(HTTPException) as hidden_complaint:
        get_my_complaint("GRV-OWNED-001", second, db_session)
    assert hidden_complaint.value.status_code == 404
