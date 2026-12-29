# Database migrations

Alembic uses the same `DATABASE_URL` setting as the backend. From the `backend`
folder, install the backend requirements and inspect the current revision with:

```powershell
python -m pip install -r requirements.txt
python -m alembic current
```

Apply pending revisions with:

```powershell
python -m alembic upgrade head
```

The first revision adds the supervisor action approval table. It is guarded
because this project already uses SQLAlchemy `create_all()` at application
startup, so the table may exist before Alembic begins tracking the schema. The
revision intentionally does not drop the table on downgrade, to protect approval
records on databases where the table predates Alembic tracking.

This is an incremental migration setup, not yet a full baseline for every
existing table. Continue using the current application startup for initial
schema creation. A complete baseline and a later switch away from startup
`create_all()` remain open work.
