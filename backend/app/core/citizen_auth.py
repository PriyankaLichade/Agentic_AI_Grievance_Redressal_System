"""Citizen password and short-lived JWT session helpers."""

import base64
import hashlib
import hmac
import json
import os
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.officer_auth import hash_password, verify_password
from app.db.models import CitizenLoginSession, CitizenUser

ACCESS_TOKEN_MINUTES = 60
_PROCESS_SECRET = secrets.token_bytes(32)


class InvalidAccessToken(ValueError):
    pass


def normalize_email(email: str) -> str:
    return email.strip().casefold()


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _signing_key() -> bytes:
    configured = os.getenv("JWT_SECRET_KEY", "").strip()
    if not configured:
        return _PROCESS_SECRET
    if len(configured.encode("utf-8")) < 32:
        raise ValueError("JWT_SECRET_KEY must contain at least 32 bytes.")
    return configured.encode("utf-8")


def issue_access_token(user: CitizenUser) -> tuple[str, datetime]:
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_MINUTES)
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": str(user.id),
        "role": "citizen",
        "jti": secrets.token_urlsafe(18),
        "iat": int(datetime.now(timezone.utc).timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    signing_input = (
        f"{_b64encode(json.dumps(header, separators=(',', ':')).encode())}."
        f"{_b64encode(json.dumps(payload, separators=(',', ':')).encode())}"
    )
    signature = hmac.new(
        _signing_key(), signing_input.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{signing_input}.{_b64encode(signature)}", expires_at


def _decode_access_token(token: str) -> dict:
    try:
        encoded_header, encoded_payload, encoded_signature = token.split(".")
        signing_input = f"{encoded_header}.{encoded_payload}"
        expected = hmac.new(
            _signing_key(), signing_input.encode("ascii"), hashlib.sha256
        ).digest()
        if not hmac.compare_digest(expected, _b64decode(encoded_signature)):
            raise InvalidAccessToken("Invalid access token.")
        header = json.loads(_b64decode(encoded_header))
        payload = json.loads(_b64decode(encoded_payload))
        if header != {"alg": "HS256", "typ": "JWT"}:
            raise InvalidAccessToken("Unsupported access token.")
        if payload.get("role") != "citizen" or not payload.get("jti"):
            raise InvalidAccessToken("Invalid access token.")
        if int(payload.get("exp", 0)) <= int(datetime.now(timezone.utc).timestamp()):
            raise InvalidAccessToken("Access token has expired.")
        int(payload["sub"])
        return payload
    except InvalidAccessToken:
        raise
    except (ValueError, TypeError, KeyError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise InvalidAccessToken("Invalid access token.") from error


def register_citizen(
    session: Session,
    *,
    email: str,
    password: str,
    display_name: str = "",
) -> CitizenUser:
    normalized_email = normalize_email(email)
    if session.scalar(select(CitizenUser.id).where(CitizenUser.email == normalized_email)):
        raise ValueError("An account with this email already exists.")
    user = CitizenUser(
        email=normalized_email,
        display_name=display_name.strip(),
        password_hash=hash_password(password),
        is_active=True,
    )
    session.add(user)
    session.flush()
    return user


def authenticate_citizen(session: Session, email: str, password: str) -> CitizenUser | None:
    user = session.scalar(
        select(CitizenUser).where(CitizenUser.email == normalize_email(email))
    )
    if user is None or not user.is_active or not verify_password(password, user.password_hash):
        return None
    return user


def create_citizen_session(
    session: Session, user: CitizenUser
) -> tuple[str, datetime]:
    token, expires_at = issue_access_token(user)
    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    session.add(CitizenLoginSession(
        token_hash=token_hash,
        user_id=user.id,
        expires_at=expires_at,
    ))
    session.flush()
    return token, expires_at


def citizen_for_token(session: Session, token: str) -> CitizenUser | None:
    try:
        claims = _decode_access_token(token)
    except InvalidAccessToken:
        return None
    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    login_session = session.get(CitizenLoginSession, token_hash)
    expiry = login_session.expires_at if login_session is not None else None
    if expiry is not None and expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    if (
        login_session is None
        or login_session.revoked_at is not None
        or expiry <= datetime.now(timezone.utc)
        or login_session.user_id != int(claims["sub"])
    ):
        return None
    user = session.get(CitizenUser, login_session.user_id)
    return user if user is not None and user.is_active else None


def revoke_citizen_token(session: Session, token: str) -> bool:
    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    login_session = session.get(CitizenLoginSession, token_hash)
    if login_session is None or login_session.revoked_at is not None:
        return False
    login_session.revoked_at = datetime.now(timezone.utc)
    session.flush()
    return True
