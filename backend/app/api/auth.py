"""Citizen account registration and JWT session APIs."""

import re
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.citizen_auth import (
    authenticate_citizen,
    citizen_for_token,
    create_citizen_session,
    register_citizen,
    revoke_citizen_token,
)
from app.db.models import CitizenUser
from app.db.session import engine

router = APIRouter(prefix="/api/auth", tags=["citizen authentication"])


class CitizenRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=12, max_length=200)
    display_name: str = Field(default="", max_length=120)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("Enter a valid email address.")
        return value

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Password must not be blank.")
        return value


class CitizenLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=200)


class CitizenUserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    display_name: str
    role: str = "citizen"


def get_auth_db(request: Request):
    database_engine = getattr(request.app.state, "database_engine", engine)
    with Session(database_engine) as session:
        yield session


def _bearer_token(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Citizen authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Citizen session is invalid.")
    return token


def current_citizen(
    authorization: Annotated[str | None, Header()] = None,
    db: Session = Depends(get_auth_db),
) -> CitizenUser:
    token = _bearer_token(authorization)
    user = citizen_for_token(db, token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Citizen session is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


@router.post("/register", response_model=CitizenUserResponse, status_code=201)
def citizen_register(
    request: CitizenRegisterRequest,
    db: Session = Depends(get_auth_db),
):
    if db.scalar(select(CitizenUser.id).where(
        CitizenUser.email == request.email.strip().casefold()
    )) is not None:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    try:
        user = register_citizen(
            db,
            email=request.email,
            password=request.password,
            display_name=request.display_name,
        )
        db.commit()
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=409, detail="An account with this email already exists."
        ) from error
    return user


@router.post("/login")
def citizen_login(
    request: CitizenLoginRequest,
    db: Session = Depends(get_auth_db),
):
    user = authenticate_citizen(db, request.email, request.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    access_token, expires_at = create_citizen_session(db, user)
    db.commit()
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_at": expires_at,
        "user": {
            "id": user.id,
            "email": user.email,
            "display_name": user.display_name,
            "role": "citizen",
        },
    }


@router.get("/me", response_model=CitizenUserResponse)
def citizen_me(user: CitizenUser = Depends(current_citizen)):
    return user


@router.post("/logout")
def citizen_logout(
    authorization: Annotated[str | None, Header()] = None,
    user: CitizenUser = Depends(current_citizen),
    db: Session = Depends(get_auth_db),
):
    token = _bearer_token(authorization)
    revoke_citizen_token(db, token)
    db.commit()
    return {"status": "logged_out", "email": user.email}
