# Agent 3: Case Memory (RAG)

Case Memory finds similar past grievances and summarizes what happened. It supplies evidence only; it never decides a case.

## Data
- Original `mock_grievance_history*.csv` is the only retrieval history.
- `grievance_category_master.csv` V1-V4 defines protected categories and current SLA.
- `policy_cases.csv` is evaluation queries only and must never be stored.

## Contract
- Agent 1 supplies `original_text`, `english_text`, `category_id`, `taluka`, `locality`, `safety_flags`.
- Agent 2 supplies the active `PolicyView` and `effective_sla_days`.
- Agent 3 returns `status`, `evidence`, `summary`, `category_votes`, `review_hint`, `trace`, `audit`.

LangGraph:
```python
graph.add_node("memory", make_memory_node(memory))
```
State keys: `case_query` and `policy_view`.

FastAPI:
```python
app.include_router(create_router(memory, get_principal, get_policy))
```
`get_principal` must read the role from a verified login. Never take role from the request.

## Setup
```powershell
pip install -r requirements-case-memory.txt
$env:CM_DATABASE_URL="postgresql://..."
python -m app.agents.case_memory.index ..\data\mock_grievance_history-DQoWAPK0.csv
python -m app.agents.case_memory.evaluate ..\data\mock_grievance_history-DQoWAPK0.csv ..\data\V4\grievance_category_master.csv ..\data\V4\policy_cases.csv
$env:CM_MIN_SCORE="0.85"
```

PostgreSQL needs pgvector. `CM_DATABASE_URL` is separate from app `DATABASE_URL`.

## Tests
`python -m unittest discover -s tests -p test_case_memory.py -t .`
Tests use an in-memory store and a spelling-based test embedder. PostgresStore integration tests require `CM_DATABASE_URL`.
