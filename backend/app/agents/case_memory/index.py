"""python -m app.agents.case_memory.index ../data/mock_grievance_history.csv"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from .embeddings import E5Embedder
from .history import read_history
from .service import CaseMemory
from .store import PostgresStore


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[4] / ".env")
    if len(sys.argv) != 2 or not os.getenv("CM_DATABASE_URL"):
        sys.exit("Set CM_DATABASE_URL, then pass the history CSV path")
    cases = read_history(sys.argv[1])
    embedder = E5Embedder(os.getenv("CM_MODEL", "intfloat/multilingual-e5-base"))
    store = PostgresStore(os.environ["CM_DATABASE_URL"], embedder.dim)
    store.create_schema()
    print(CaseMemory(store, embedder).index(cases))
