import os
from pathlib import Path

import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents.case_memory.embeddings import E5Embedder
from app.agents.case_memory.store import PostgresStore
from app.db.models import Base
from app.main import app


def _cm_dsn():
    values = dotenv_values(Path(__file__).resolve().parents[2] / ".env")
    return os.getenv("CM_DATABASE_URL", "").strip() or values.get(
        "CM_DATABASE_URL", ""
    ).strip()


@pytest.mark.skipif(not _cm_dsn(), reason="CM_DATABASE_URL is not configured")
def test_postgres_store_real_schema_fingerprints_and_candidates():
    store = PostgresStore(_cm_dsn(), 768)
    store.create_schema()
    fingerprints = store.fingerprints()
    assert fingerprints
    assert all(fingerprint for fingerprint in fingerprints.values())

    embedder = E5Embedder("intfloat/multilingual-e5-base")
    vector = embedder.embed_query("water supply irregular")
    candidates = store.candidates(vector, {"water", "supply"}, 5)
    assert candidates
    assert all(hasattr(case, "case_id") for case, _score in candidates)


@pytest.mark.skipif(not _cm_dsn(), reason="CM_DATABASE_URL is not configured")
def test_real_e5_language_queries_and_unrelated_query():
    embedder = E5Embedder("intfloat/multilingual-e5-base")
    english = embedder.embed_query("Water supply is irregular in Islapur")
    queries = {
        "marathi": "इस्लापुरमध्ये पाणीपुरवठा अनियमित आहे",
        "hindi": "इस्लापुर में पानी की आपूर्ति अनियमित है",
        "romanised": "Islapur mein paani ki supply aniyamit hai",
        "unrelated": "zzqx vvkw jjpd",
    }
    similarities = {
        label: sum(a * b for a, b in zip(english, embedder.embed_query(text)))
        for label, text in queries.items()
    }
    assert similarities["marathi"] >= 0.85
    assert similarities["hindi"] >= 0.85
    assert similarities["romanised"] >= 0.85
    assert similarities["unrelated"] < 0.85


@pytest.mark.skipif(not _cm_dsn(), reason="CM_DATABASE_URL is not configured")
def test_memory_router_uses_verified_officer_login(monkeypatch):
    monkeypatch.setenv("DEMO_OFFICER_USERNAME", "case-memory-officer")
    monkeypatch.setenv(
        "DEMO_OFFICER_PASSWORD",
        "Case-Memory-Officer-Password-21!",
    )
    monkeypatch.setenv("DEMO_SUPERVISOR_USERNAME", "case-memory-supervisor")
    monkeypatch.setenv(
        "DEMO_SUPERVISOR_PASSWORD",
        "Case-Memory-Supervisor-Password-21!",
    )
    database_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(database_engine)
    app.state.database_engine = database_engine
    try:
        with TestClient(app) as client:
            login = client.post(
                "/officer/auth/login",
                json={
                    "username": "case-memory-officer",
                    "password": "Case-Memory-Officer-Password-21!",
                },
            )
            assert login.status_code == 200, login.text
            token = login.json()["access_token"]
            search = client.post(
                "/memory/search",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "original_text": "Water supply is irregular",
                    "english_text": "",
                    "category_id": None,
                    "taluka": "",
                    "locality": "",
                    "safety_flags": [],
                },
            )
            assert search.status_code == 200, search.text
            assert "status" in search.json()
            assert client.post(
                "/memory/search",
                json={"original_text": "Water supply is irregular"},
            ).status_code == 401
    finally:
        del app.state.database_engine
        database_engine.dispose()
