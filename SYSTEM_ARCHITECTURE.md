# AI_Redressable_Intelligence_System Architecture

## Documented target

AI_Redressable_Intelligence_System is a public grievance lifecycle platform: multimodal multilingual intake; six specialist agents orchestrated by LangGraph; evidence-backed routing and duplicate grouping; explainable SLA risk and escalation; human-controlled officer action; citizen tracking; and senior administrative insights. Individual complaint records remain intact even when related reports share an incident. Physical infrastructure work goes to authorized officers; AI action is limited to eligible, authorized digital services.

## Existing architecture

```text
Next.js pages ── HTTP ── FastAPI app
                            ├── conversational IntakeAgent (LangGraph)
                            ├── policy/safety/masking
                            ├── duplicate and case-memory services
                            ├── SLA, recurrence, action/outbox and audit services
                            └── SQLAlchemy ── PostgreSQL/pgvector or SQLite tests
```

The current app uses capability tokens for draft and citizen tracking, database-backed officer sessions and roles, and an outbox with a simulated delivery adapter. Langfuse is optional and configured to send only whitelisted metadata. Startup currently calls `create_all`; Alembic is not present. Existing pages are intake, officer and tracking. PostgreSQL is the runtime default and SQLite is used by tests. Although Compose uses a pgvector image, case embeddings are currently stored as JSON and compared in application code; ChromaDB, Redis and PostGIS are not implemented.

## Target architecture increments

```text
Citizen / Officer / Senior Admin UI (retain Next.js initially)
                         │ REST + authenticated ownership/role scopes
                         ▼
FastAPI routers → application services → LangGraph lifecycle
                                      │ shared typed state + checkpoints
                                      ├─ Understanding agent (reuse intake)
                                      ├─ Verification agent (new)
                                      ├─ Retrieval agent (new; reuse case memory)
                                      ├─ Grouping agent (reuse duplicate service)
                                      ├─ Predictive intelligence (new; reuse SLA)
                                      └─ Action agent (reuse authorized action/outbox)
                         │                    │ human approval interrupts
                         ▼                    ▼
SQLAlchemy repositories / Alembic migrations / audit + execution records
  ├─ PostgreSQL source of truth; ChromaDB semantic knowledge retrieval; PostGIS geography; Redis cache/queue
  ├─ complaint, evidence, location, assignment, SLA, approval, notification
  └─ knowledge documents and agent execution/recommendation records
                         │
Configured adapters: speech-to-text, OCR, file storage, LLM, notifications
```

## Workflow contract

1. Receive a citizen complaint draft with original text, language preference, location and validated attachment metadata.
2. Understanding produces validated structured fields, language and uncertainty.
3. Verification checks required fields, evidence relevance/OCR, privacy and safety. Uncertain results proceed to human review, never automatic rejection solely due to uncertainty.
4. Retrieval returns policy, department, SLA and historical-case references with recommendations.
5. Grouping scores semantic similarity, verified geography and time. It links reports to an incident while retaining every complaint ID; sensitive records remain excluded as current policy requires.
6. Predictive intelligence evaluates current deadlines, workload and history. If data is insufficient, return an explicitly labelled rule baseline and confidence limitation.
7. Action proposes routing, notification, escalation or status changes. Sensitive/irreversible actions wait for authorized human approval. All outcomes are auditable and idempotent.
8. Persist lifecycle state and execution records, then expose status/timeline to citizen, work queue to officers, and aggregated actual-record metrics to senior administrators.

## Security and data boundaries

- Keep complaint text and direct identifiers out of Langfuse traces; retain current masking and whitelist policy.
- Enforce citizen ownership in every complaint/evidence/timeline query. Keep token lookup capability narrow and non-enumerating.
- Enforce role and department scope on officer actions; senior administration is a separate role.
- Validate file size/type and store outside public web roots using a configurable adapter.
- Keep external services optional for basic intake and lifecycle operations; record adapter failure without losing the complaint.
- Use database transactions for complaint confirmation, incident links, assignments, action records and status history.

## Technology divergence record

The supplied master prompt prefers Vite/React Router, while this repository has working Next.js pages and API integration. The plan retains Next.js initially to preserve working code; this is an explicit technical deviation, not a statement that the requested stack is already present. PostgreSQL is primary. The prompt/PPT explicitly require ChromaDB, PostGIS and Redis capabilities; they remain implementation gaps. Existing JSON/E5 case memory must be retained or migrated with a documented adapter and verified data-preservation path.

## Operational constraints

Current external outbound notifications are simulated. No authorized government integration is evidenced. Voice/OCR/LLM may need model or provider configuration. Historical synthetic records do not establish real-world prediction accuracy. The PDF references CPGRAMS, BHASHINI, DARPG, NITI Aayog and the DPDP Act; these references inform requirements but do not establish integrations or legal compliance. Its architecture and dashboard images were inspected directly.
