# AI_Redressable_Intelligence_System

Turns a submit-and-wait grievance portal into an assisted redressal workflow:
citizens describe problems in their own words, AI structures them, policy rules
decide what may be automated, and officers handle sensitive or uncertain cases.

## Features
- Chat intake in Marathi, Hindi, English and romanised text
- Draft confirmation before a ticket is submitted
- Policy engine driven by a category master file
- Keyword and LLM safety screening; AI cannot close sensitive cases
- Masking of phone numbers, emails and Aadhaar-like numbers
- Officer and supervisor dashboard with role-based access
- Resolution confirmation and dispute with automatic reopening
- Mock webhooks and simulated notifications with retry
- AI action audit log
- Optional privacy-safe Langfuse traces for confirmed grievances

## Planned
- Voice intake
- Hotspot map, decision receipt, safety vs automation chart

## Tech stack
FastAPI, LangGraph, Next.js, Tailwind CSS, PostgreSQL,
Gemini and Groq

## Run locally (Windows)
Copy `.env.example` to `.env`, set private officer credentials, and put the
CSV files in `data/`. PostgreSQL is the configured runtime database; Docker
Compose starts the local PostgreSQL/pgvector service on port 5433.

```powershell
docker compose up -d db
```

Then in the backend terminal:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m app.db.import_data ../data
uvicorn app.main:app --reload --port 8001
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

App: http://localhost:3000 | API docs: http://localhost:8001/docs

## Semantic case memory and duplicate matching
Local multilingual embeddings use `intfloat/multilingual-e5-base` by default.
Set `MEMORY_EMBEDDING_MODEL=intfloat/multilingual-e5-small` for a smaller model.
The E5 index records the model name and is rebuilt when a case-memory search
finds that the configured model changed. Rebuild it manually from `backend/`:

```powershell
python -m app.db.reindex_memory
```

Duplicate and retrieval cutoffs are calibrated from labelled synthetic
multilingual examples, not universal guarantees. Category, verified-location,
and time-window gates remain in force. If the embedding model cannot load,
the dashboard labels lexical fallback explicitly; that mode can suggest a
possible duplicate but cannot auto-group it.

## Optional Langfuse tracing
Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and (if self-hosted)
`LANGFUSE_BASE_URL` in `.env` to enable private traces. The app continues
normally when the SDK is unavailable, Langfuse is unreachable, or credentials
are absent. Trace spans follow Intake -> Case Memory -> Policy -> Decision ->
Action and contain only whitelisted codes, model labels, scores, timings, and
safe reason codes. Complaint text and other direct identifiers are not sent;
automatic observation input/output capture is disabled. Sensitive traces omit
retrieved case IDs and scores.

The script submits three synthetic complaints through the actual intake and
confirmation API using the configured LLM and local E5 model, with an isolated
temporary database. The stages and outcomes in the public traces are emitted by
the running application pipeline; the script does not hand-author spans:

```powershell
cd backend
python -m scripts.create_synthetic_langfuse_traces
```

If the live LLM provider is rate-limited, add `--fixture-llm`. This still runs
the actual API, policy, duplicate, action, and trace pipeline, but uses
deterministic synthetic intake/safety outputs and labels the model accordingly.

See the [Langfuse Python SDK instrumentation docs](https://langfuse.com/docs/observability/sdk/instrumentation).

## Limitations
- Webhooks and messaging are simulated
- AI output can be wrong; sensitive and uncertain cases need human review
- Masking does not detect names or addresses
- Prototype with synthetic data, not an official government service
- Schema startup currently uses SQLAlchemy `create_all`; Alembic migrations
  have not yet been added

## Data
Development uses synthetic HackFusion mock data. Village names come from the
Local Government Directory, Government of India.
