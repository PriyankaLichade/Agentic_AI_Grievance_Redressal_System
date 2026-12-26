import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import install_audit_append_only

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
except ImportError:
    pass

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://grievance:grievance@localhost:5433/grievance",
)
engine = create_engine(DATABASE_URL)
install_audit_append_only(engine)
SessionLocal = sessionmaker(engine)
