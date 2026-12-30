from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.db.models import Base


def migrate_database(engine: Engine) -> None:
    """Apply additive schema changes while preserving all existing records."""
    Base.metadata.create_all(engine)
    if engine.dialect.name == "sqlite":
        _migrate_sqlite_officer_roles(engine)
    elif engine.dialect.name == "postgresql":
        _migrate_postgres_officer_roles(engine)


def _migrate_sqlite_officer_roles(engine: Engine) -> None:
    with engine.connect() as connection:
        if not inspect(connection).has_table("officer_users"):
            return
        definition = connection.scalar(text(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='officer_users'"
        )) or ""
        normalized = definition.casefold().replace('"', "'")
        if "senior_officer" in normalized and "administrator" in normalized:
            return

        raw = connection.connection
        cursor = raw.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=OFF")
            cursor.execute("BEGIN IMMEDIATE")
            cursor.execute("""
                CREATE TABLE officer_users_new (
                    id INTEGER PRIMARY KEY,
                    username VARCHAR NOT NULL UNIQUE,
                    password_hash VARCHAR NOT NULL,
                    role VARCHAR NOT NULL CHECK (
                        role IN ('officer', 'supervisor', 'senior_officer', 'administrator')
                    ),
                    is_active BOOLEAN NOT NULL,
                    created_at DATETIME NOT NULL
                )
            """)
            cursor.execute("""
                INSERT INTO officer_users_new
                    (id, username, password_hash, role, is_active, created_at)
                SELECT id, username, password_hash, role, is_active, created_at
                FROM officer_users
            """)
            cursor.execute("DROP TABLE officer_users")
            cursor.execute("ALTER TABLE officer_users_new RENAME TO officer_users")
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS ix_officer_users_username "
                "ON officer_users (username)"
            )
            cursor.execute("COMMIT")
        except Exception:
            if raw.in_transaction:
                cursor.execute("ROLLBACK")
            raise
        finally:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()


def _migrate_postgres_officer_roles(engine: Engine) -> None:
    with engine.begin() as connection:
        constraints = inspect(connection).get_check_constraints("officer_users")
        for constraint in constraints:
            if constraint["name"] == "valid_officer_role":
                sqltext = (constraint.get("sqltext") or "").casefold()
                if "senior_officer" in sqltext and "administrator" in sqltext:
                    return
                connection.execute(text(
                    "ALTER TABLE officer_users DROP CONSTRAINT valid_officer_role"
                ))
                break
        connection.execute(text(
            "ALTER TABLE officer_users ADD CONSTRAINT valid_officer_role "
            "CHECK (role IN ('officer', 'supervisor', 'senior_officer', 'administrator'))"
        ))
