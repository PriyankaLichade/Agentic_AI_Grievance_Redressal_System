"""Two interchangeable stores: in memory (tests) and PostgreSQL + pgvector."""
import dataclasses
import hashlib
import json
import re
from pathlib import Path

from .contracts import Case

STOP = set("the a an is are was in on at near of to and or for has have been not "
           "my i we it this that there with from please".split())


def tokens(text):
    parts = re.split(r"[\s.,;:!?()\[\]\"'/|\-\u0964]+", text.lower())
    return {p for p in parts if len(p) > 1 and p not in STOP}


def fingerprint(case, model):
    payload = json.dumps([dataclasses.asdict(case), model], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class InMemoryStore:
    def __init__(self):
        self.rows = {}

    def fingerprints(self):
        return {cid: row[2] for cid, row in self.rows.items()}

    def save(self, upserts, delete_ids):
        for case, vector, mark in upserts:
            self.rows[case.case_id] = (case, vector, mark)
        for cid in delete_ids:
            self.rows.pop(cid, None)

    def candidates(self, vector, words, limit):
        scored = [(case, sum(a * b for a, b in zip(vector, v)))
                  for case, v, _ in self.rows.values()]
        scored.sort(key=lambda item: (-item[1], item[0].case_id))
        return scored[:limit]


class PostgresStore:
    def __init__(self, dsn, dim=768):
        import psycopg
        self.psycopg, self.dsn, self.dim = psycopg, dsn, dim

    def _connect(self):
        return self.psycopg.connect(self.dsn)

    def create_schema(self):
        sql = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
        with self._connect() as conn:
            for statement in sql.replace("__DIM__", str(int(self.dim))).split(";"):
                if statement.strip():
                    conn.execute(statement)

    def fingerprints(self):
        with self._connect() as conn:
            return dict(conn.execute("SELECT case_id, fingerprint FROM cm_cases").fetchall())

    def save(self, upserts, delete_ids):
        with self._connect() as conn:
            for case, vector, mark in upserts:
                conn.execute(
                    "INSERT INTO cm_cases (case_id, data, search_text, embedding, fingerprint) "
                    "VALUES (%s, %s, %s, %s::vector, %s) ON CONFLICT (case_id) DO UPDATE SET "
                    "data = EXCLUDED.data, search_text = EXCLUDED.search_text, "
                    "embedding = EXCLUDED.embedding, fingerprint = EXCLUDED.fingerprint",
                    (case.case_id, json.dumps(dataclasses.asdict(case)),
                     f"{case.text} {case.locality} {case.taluka}", json.dumps(vector), mark))
            if delete_ids:
                conn.execute("DELETE FROM cm_cases WHERE case_id = ANY(%s)", (list(delete_ids),))

    def candidates(self, vector, words, limit):
        literal = json.dumps(vector)
        select = "SELECT data, 1 - (embedding <=> %s::vector) FROM cm_cases "
        found = {}
        with self._connect() as conn:
            rows = conn.execute(select + "ORDER BY embedding <=> %s::vector LIMIT %s",
                                (literal, literal, limit)).fetchall()
            if words:
                rows += conn.execute(
                    select + "WHERE to_tsvector('simple', search_text) @@ "
                    "websearch_to_tsquery('simple', %s) "
                    "ORDER BY embedding <=> %s::vector LIMIT %s",
                    (literal, " or ".join(sorted(words)), literal, limit)).fetchall()
        for data, similarity in rows:
            found[data["case_id"]] = (Case(**data), float(similarity))
        return list(found.values())
