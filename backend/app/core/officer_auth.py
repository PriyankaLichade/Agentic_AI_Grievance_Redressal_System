import base64
import binascii
import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import OfficerLoginSession, OfficerUser

_HASH_ITERATIONS = 310_000
_SESSION_HOURS = 8


def normalize_username(username: str) -> str:
    return username.strip().casefold()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _HASH_ITERATIONS
    )
    return "$".join((
        "pbkdf2_sha256",
        str(_HASH_ITERATIONS),
        base64.urlsafe_b64encode(salt).decode("ascii"),
        base64.urlsafe_b64encode(digest).decode("ascii"),
    ))


def verify_password(password: str, password_hash: str) -> bool:
    try:
        algorithm, iterations, encoded_salt, encoded_digest = password_hash.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        iteration_count = int(iterations)
        if not 100_000 <= iteration_count <= 1_000_000:
            return False
        salt = base64.urlsafe_b64decode(encoded_salt.encode("ascii"))
        expected = base64.urlsafe_b64decode(encoded_digest.encode("ascii"))
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, iteration_count
        )
    except (ValueError, TypeError, binascii.Error):
        return False
    return hmac.compare_digest(actual, expected)


def seed_demo_users(session: Session) -> None:
    configured = (
        (
            "DEMO_OFFICER_USERNAME",
            "DEMO_OFFICER_PASSWORD",
            "officer",
        ),
        (
            "DEMO_SUPERVISOR_USERNAME",
            "DEMO_SUPERVISOR_PASSWORD",
            "supervisor",
        ),
        (
            "DEMO_ADMIN_USERNAME",
            "DEMO_ADMIN_PASSWORD",
            "administrator",
        ),
        (
            "DEMO_SENIOR_OFFICER_USERNAME",
            "DEMO_SENIOR_OFFICER_PASSWORD",
            "senior_officer",
        ),
    )
    seen_usernames: set[str] = set()
    for username_key, password_key, role in configured:
        username = os.getenv(username_key, "").strip()
        password = os.getenv(password_key, "")
        if not username and not password:
            continue
        if not username or not password:
            raise ValueError(f"{username_key} and {password_key} must both be configured.")
        if len(password) < 12:
            raise ValueError(f"{password_key} must contain at least 12 characters.")
        normalized = normalize_username(username)
        if normalized in seen_usernames:
            raise ValueError("Demo officer usernames must be unique across roles.")
        seen_usernames.add(normalized)

        user = session.scalar(
            select(OfficerUser).where(OfficerUser.username == normalized)
        )
        if user is None:
            user = OfficerUser(
                username=normalized,
                password_hash=hash_password(password),
                role=role,
                is_active=True,
            )
        else:
            user.password_hash = hash_password(password)
            user.role = role
            user.is_active = True
        session.add(user)
    session.commit()


def authenticate_user(
    session: Session,
    username: str,
    password: str,
) -> OfficerUser | None:
    normalized = normalize_username(username)
    user = session.scalar(
        select(OfficerUser).where(OfficerUser.username == normalized)
    )
    if user is None or not user.is_active or not verify_password(password, user.password_hash):
        return None
    return user


def create_login_session(
    session: Session,
    user: OfficerUser,
) -> tuple[str, datetime]:
    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(hours=_SESSION_HOURS)
    session.add(OfficerLoginSession(
        token_hash=hashlib.sha256(token.encode("utf-8")).hexdigest(),
        user_id=user.id,
        expires_at=expires_at,
    ))
    session.flush()
    return token, expires_at


def user_for_token(session: Session, token: str) -> OfficerUser | None:
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    login_session = session.get(OfficerLoginSession, token_hash)
    if login_session is None or login_session.revoked_at is not None:
        return None
    expires_at = login_session.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= datetime.now(timezone.utc):
        return None
    user = session.get(OfficerUser, login_session.user_id)
    return user if user is not None and user.is_active else None


def revoke_login_session(session: Session, token: str) -> bool:
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    login_session = session.get(OfficerLoginSession, token_hash)
    if login_session is None or login_session.revoked_at is not None:
        return False
    login_session.revoked_at = datetime.now(timezone.utc)
    session.add(login_session)
    session.flush()
    return True
