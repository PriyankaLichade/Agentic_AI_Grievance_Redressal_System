"""Additive schema upgrade for the autonomous execution database foundation."""
from sqlalchemy import inspect

from app.db.models import Base

PHASE2_TABLES = frozenset({
    "action_executions",
    "assignment_history",
    "officer_profiles",
    "email_notifications",
    "whatsapp_notifications",
    "webhook_executions",
})


def ensure_phase2_schema(database_engine) -> None:
    """Create missing Phase 2 tables without altering existing tables."""
    Base.metadata.create_all(database_engine)
    inspector = inspect(database_engine)
    missing = PHASE2_TABLES - set(inspector.get_table_names())
    if missing:
        raise RuntimeError(
            "Phase 2 schema upgrade did not create tables: "
            + ", ".join(sorted(missing))
        )


def verify_phase2_schema(database_engine) -> dict[str, bool]:
    """Return table presence for tests and diagnostics."""
    existing = set(inspect(database_engine).get_table_names())
    return {
        table_name: table_name in existing
        for table_name in sorted(PHASE2_TABLES)
    }
