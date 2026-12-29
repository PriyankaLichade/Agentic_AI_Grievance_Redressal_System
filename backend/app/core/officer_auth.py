import base64
import binascii
import hashlib
import hmac
import os
import secrets
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import case, delete, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.db.models import LoginThrottle, OfficerLoginSession, OfficerUser

_HASH_ITERATIONS = 310_000
_SESSION_HOURS = 8
_LOGIN_FAILURE_WINDOW_SECONDS = 900
_LOGIN_LOCKOUT_SECONDS = 900
_LOGIN_MAX_FAILURES = 5
_failures_since_cleanup = 0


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
    )
    officer_username = os.getenv("DEMO_OFFICER_USERNAME", "").strip()
    officer_password = os.getenv("DEMO_OFFICER_PASSWORD", "")
    if not officer_username or not officer_password:
        raise ValueError(
            "DEMO_OFFICER_USERNAME and DEMO_OFFICER_PASSWORD are required."
        )
    seen_usernames: set[str] = set()
    for username_key, password_key, role in configured:
        username = os.getenv(username_key, "").strip()
        password = os.getenv(password_key, "")
        if not username and not password:
            continue
        if not username or not password:
            raise ValueError(f"{username_key} and {password_key} must both be configured.")
        character_classes = sum((
            any(char.islower() for char in password),
            any(char.isupper() for char in password),
            any(char.isdigit() for char in password),
            any(not char.isalnum() for char in password),
        ))
        if len(password) < 16 or len(set(password)) < 8 or character_classes < 3:
            raise ValueError(f"{password_key} must be a non-default password of at least 16 characters.")
        normalized = normalize_username(username)
        if normalized in {"admin", "officer", "supervisor", "administrator", "root"}:
            raise ValueError(f"{username_key} must not use a default or privileged name.")
        if password.casefold() in normalized or normalized in password.casefold():
            raise ValueError(f"{password_key} must not contain the username.")
        if normalized in seen_usernames:
            raise ValueError("Configured officer usernames must be unique across roles.")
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


def login_is_locked(session: Session, username: str) -> bool:
    key = hashlib.sha256(normalize_username(username).encode("utf-8")).hexdigest()
    throttle = session.get(LoginThrottle, key)
    if throttle is None or throttle.locked_until is None:
        return False
    if throttle.locked_until <= time.time():
        throttle.locked_until = None
        throttle.failed_attempts = 0
        session.flush()
        return False
    return True


def record_login_failure(session: Session, username: str) -> None:
    global _failures_since_cleanup
    now = time.time()
    key = hashlib.sha256(normalize_username(username).encode("utf-8")).hexdigest()
    table = LoginThrottle.__table__
    insert = {
        "sqlite": sqlite_insert,
        "postgresql": postgresql_insert,
    }.get(session.get_bind().dialect.name)
    if insert is None:
        raise RuntimeError(
            f"Login lockout is unsupported for database dialect "
            f"{session.get_bind().dialect.name}."
        )
    reset_window = table.c.window_started_at <= now - _LOGIN_FAILURE_WINDOW_SECONDS
    incremented = case((reset_window, 1), else_=table.c.failed_attempts + 1)
    lock_after_failure = case(
        (incremented >= _LOGIN_MAX_FAILURES, now + _LOGIN_LOCKOUT_SECONDS),
        else_=None,
    )
    session.execute(
        insert(table).values(
            account_hash=key,
            failed_attempts=1,
            window_started_at=now,
            locked_until=None,
        ).on_conflict_do_update(
            index_elements=[table.c.account_hash],
            set_={
                "failed_attempts": incremented,
                "window_started_at": case(
                    (reset_window, now),
                    else_=table.c.window_started_at,
                ),
                "locked_until": case(
                    (reset_window, lock_after_failure),
                    else_=case(
                        (incremented >= _LOGIN_MAX_FAILURES, now + _LOGIN_LOCKOUT_SECONDS),
                        else_=table.c.locked_until,
                    ),
                ),
            },
        )
    )
    _failures_since_cleanup += 1
    if _failures_since_cleanup >= 200:
        session.execute(
            delete(LoginThrottle).where(
                LoginThrottle.window_started_at < now - _LOGIN_FAILURE_WINDOW_SECONDS,
                (LoginThrottle.locked_until.is_(None))
                | (LoginThrottle.locked_until < now),
            )
        )
        _failures_since_cleanup = 0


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
