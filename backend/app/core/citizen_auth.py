import hashlib
import hmac
import importlib
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Protocol

from sqlalchemy import case, update
from sqlalchemy.orm import Session

from app.db.models import CitizenLoginSession, CitizenOtpChallenge

OTP_TTL_MINUTES = 5
OTP_MAX_ATTEMPTS = 5
SESSION_HOURS = 8
_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}$")
_PHONE = re.compile(r"^\+?[1-9]\d{7,14}$")


class OtpProvider(Protocol):
    def send_otp(self, identifier: str, code: str) -> None: ...


class DevelopmentOtpProvider:
    """Local-only provider; the API may return codes only outside production."""

    def send_otp(self, identifier: str, code: str) -> None:
        return None


def load_otp_provider():
    configured = os.getenv("CITIZEN_OTP_PROVIDER", "development").strip()
    if configured == "development":
        return DevelopmentOtpProvider()
    if ":" not in configured:
        raise ValueError("CITIZEN_OTP_PROVIDER must be development or module:factory.")
    module_name, factory_name = configured.split(":", 1)
    factory = getattr(importlib.import_module(module_name), factory_name)
    provider = factory()
    if not callable(getattr(provider, "send_otp", None)):
        raise ValueError("Configured citizen OTP provider must implement send_otp().")
    return provider


def validate_identifier(value: str) -> str:
    normalized = value.strip().casefold()
    if not (_EMAIL.fullmatch(normalized) or _PHONE.fullmatch(normalized)):
        raise ValueError("Enter a valid email address or E.164 phone number.")
    return normalized


def identifier_hash(identifier: str) -> str:
    pepper = _identity_pepper()
    return hmac.new(
        pepper.encode("utf-8"),
        identifier.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _identity_pepper() -> str:
    pepper = os.getenv("CITIZEN_IDENTITY_PEPPER", "")
    if not pepper and os.getenv("APP_ENV", "development").casefold() != "production":
        pepper = "development-only-identity-pepper"
    if len(pepper) < 32:
        raise ValueError("CITIZEN_IDENTITY_PEPPER must contain at least 32 characters.")
    return pepper


def code_hash(challenge_id: str, code: str) -> str:
    return hmac.new(
        _identity_pepper().encode("utf-8"),
        f"{challenge_id}:{code}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def create_challenge(
    db: Session,
    *,
    identifier: str,
    purpose: str,
) -> tuple[CitizenOtpChallenge, str]:
    code = f"{secrets.randbelow(1_000_000):06d}"
    challenge = CitizenOtpChallenge(
        id=secrets.token_urlsafe(24),
        identifier_hash=identifier_hash(identifier),
        purpose=purpose,
        code_hash="",
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=OTP_TTL_MINUTES),
    )
    challenge.code_hash = code_hash(challenge.id, code)
    db.add(challenge)
    db.flush()
    return challenge, code


def verify_challenge(
    db: Session,
    *,
    challenge_id: str,
    identifier: str,
    purpose: str,
    code: str,
) -> tuple[CitizenLoginSession, str] | None:
    challenge = db.get(CitizenOtpChallenge, challenge_id)
    if (
        challenge is None
        or challenge.consumed_at is not None
        or challenge.purpose != purpose
    ):
        return None
    now = datetime.now(timezone.utc)
    expires_at = challenge.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= now or challenge.attempts >= OTP_MAX_ATTEMPTS:
        return None

    identifier_digest = identifier_hash(identifier)
    valid_code = (
        hmac.compare_digest(challenge.identifier_hash, identifier_digest)
        and hmac.compare_digest(challenge.code_hash, code_hash(challenge.id, code))
    )
    updated = db.execute(
        update(CitizenOtpChallenge)
        .where(
            CitizenOtpChallenge.id == challenge.id,
            CitizenOtpChallenge.consumed_at.is_(None),
            CitizenOtpChallenge.attempts < OTP_MAX_ATTEMPTS,
            CitizenOtpChallenge.expires_at > now,
        )
        .values(
            attempts=CitizenOtpChallenge.attempts + 1,
            consumed_at=case((valid_code, now), else_=CitizenOtpChallenge.consumed_at),
        )
        .execution_options(synchronize_session=False)
    )
    if updated.rowcount != 1 or not valid_code:
        return None

    token = secrets.token_urlsafe(32)
    login_session = CitizenLoginSession(
        token_hash=hashlib.sha256(token.encode("utf-8")).hexdigest(),
        identifier_hash=identifier_digest,
        expires_at=now + timedelta(hours=SESSION_HOURS),
    )
    db.add(login_session)
    db.flush()
    return login_session, token


def session_for_token(db: Session, token: str) -> CitizenLoginSession | None:
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    login_session = db.get(CitizenLoginSession, token_hash)
    if login_session is None:
        return None
    expires_at = login_session.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return login_session if expires_at > datetime.now(timezone.utc) else None
