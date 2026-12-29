import hashlib
import math
import time

from fastapi import HTTPException, Request
from sqlalchemy import case, delete
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.db.models import RateLimitBucket

_CLEANUP_EVERY = 200
_requests_since_cleanup = 0


def _key(scope: str, value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return f"{scope}:{digest}"


def enforce_rate_limit(
    db: Session,
    request: Request,
    *,
    scope: str,
    account: str,
    ip_limit: int,
    account_limit: int,
    window_seconds: int,
) -> None:
    global _requests_since_cleanup
    now = time.time()
    cutoff = now - window_seconds
    address = request.client.host if request.client else "unknown"
    bucket_keys = (_key(f"{scope}:ip", address), _key(f"{scope}:account", account))
    table = RateLimitBucket.__table__
    dialect = db.get_bind().dialect.name
    insert = {
        "sqlite": sqlite_insert,
        "postgresql": postgresql_insert,
    }.get(dialect)
    if insert is None:
        raise RuntimeError(f"Rate limiting is unsupported for database dialect {dialect}.")

    for bucket_key, limit in zip(bucket_keys, (ip_limit, account_limit), strict=True):
        reset_window = table.c.window_started_at <= cutoff
        statement = insert(table).values(
            bucket_key=bucket_key,
            window_started_at=now,
            hits=1,
        ).on_conflict_do_update(
            index_elements=[table.c.bucket_key],
            set_={
                "window_started_at": case((reset_window, now), else_=table.c.window_started_at),
                "hits": case((reset_window, 1), else_=table.c.hits + 1),
            },
        ).returning(table.c.hits, table.c.window_started_at)
        hits, window_started_at = db.execute(statement).one()
        if hits > limit:
            db.commit()
            retry_after = max(1, math.ceil(window_started_at + window_seconds - now))
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

    _requests_since_cleanup += 1
    if _requests_since_cleanup >= _CLEANUP_EVERY:
        db.execute(delete(table).where(table.c.window_started_at < now - 86_400))
        _requests_since_cleanup = 0
    db.commit()
