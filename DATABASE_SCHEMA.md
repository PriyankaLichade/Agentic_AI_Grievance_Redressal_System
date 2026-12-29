# AI_Redressable_Intelligence_System Database Schema Review

## Existing schema

SQLAlchemy declarations are in `backend/app/db/models.py`. Citizen additions are `CitizenUser`, `CitizenLoginSession`, `CitizenDraftOwnership`, and `CitizenComplaintOwnership`, alongside the existing department, category, grievance, intake, officer, assignment, memory, duplicate, SLA, recurrence, outbox and audit models. The primary database URL is configurable, PostgreSQL/psycopg and pgvector are dependencies, Compose runs PostgreSQL with pgvector, and tests use SQLite. Schema initialization currently uses `Base.metadata.create_all`; Alembic migrations are absent.

Current strengths include reference-number and private-access data, complaint/draft separation, individual grievances linked to incidents, assignment, resolution, outbox/idempotency, duplicate assessment, SLA alerts, recurrence signals and append-only audit. Current location data is principally structured JSON/text; no PostGIS coordinate model was found. `CaseMemoryEmbedding.embedding` and `TextEmbeddingCache.embedding` are JSON arrays; current search uses application-side cosine similarity, not ChromaDB or pgvector query operators.

## Target normalized model additions

Add incrementally through Alembic, preserving all current records and relationships:

| Target entity | Purpose / key relationships | Existing counterpart |
|---|---|---|
| `Role` / citizen-capable `User` | Account identity, password hash, active state, role membership | `OfficerUser`, `OfficerLoginSession`; citizen capability token |
| `Taluka`, `Jurisdiction`, `DepartmentRoutingRule` | Configurable geographic and category-based department routing | `Department`, `Category`, `CaseAssignment` |
| `ComplaintAttachment` | Complaint, safe storage key, media type, size, checksum, upload status | None |
| `ComplaintLocation` | Complaint, address/place, latitude/longitude, verification source/status and PostGIS geography/index | `Grievance.location` JSON |
| `ComplaintEvidence` | Attachment/OCR evidence references, relevance and verification status, warnings | None |
| `ComplaintStatusHistory` | Append-only status changes, actor, timestamp and reason | Partially represented through `AuditLog` |
| `DuplicateComplaintLink` / `ComplaintCluster` | Individual complaint links to incident/cluster, score, method and reviewer; never remove complaint IDs | `Incident`, `DuplicateAssessment` |
| `SlaRule` / `SlaTracking` | Configurable rule and per-complaint deadline, current risk and breach | `Category.sla_days`, `SlaAlert` |
| `EscalationRecord` | Escalation target, level, reason, actor and time | Partially represented by `SlaAlert` and audit |
| `Notification` | Recipient, channel, template/status, retry/idempotency and timestamps | `OutboxEvent` |
| `KnowledgeDocument` | Versioned policy/department/SLA source, metadata, effective dates and storage, indexed for ChromaDB semantic retrieval | None; `History` is historical cases |
| `AgentExecution` | Workflow/run ID, agent, input/output safe summaries, status, timings, retries and error code | `IntakeTraceState` and Langfuse metadata only |
| `AIRecommendation` | Recommendation type, evidence references, confidence, status and decision | Partially represented through audit/duplicate assessment |
| `HumanApproval` | Pending/approved/rejected action, authorized reviewer and decision timestamp | None |
| `ResolutionRecord` / feedback | Resolution, citizen response, feedback and reopening history | `ResolutionProposal` |

Avoid duplicate sources of truth: migrate/extend the existing incident, case assignment, resolution, outbox and audit concepts where practical. Introduce a new table only when it provides a distinct durable lifecycle record required by the documents.

## Migration and integrity requirements

- Add Alembic baseline from the current deployed schema, then incremental revisions; do not drop/recreate current tables.
- Preserve `Grievance` primary keys and `reference_no` values when adding account ownership and location/evidence relationships.
- Use foreign keys, uniqueness/idempotency constraints, indexed status/department/deadline/owner fields, UTC timestamps and explicit status values.
- Keep complaint-to-incident many-to-one/many-to-many linkage without merging or deleting individual complaints.
- Keep audit/status history append-only. Use transaction boundaries for confirmation, routing, status change, approvals and notifications/outbox enqueue.
- Treat file bytes as storage-adapter data; database stores validated metadata and opaque storage keys.
- Implement PostGIS geography/indexes for proximity analysis and define coordinate access/retention. Retain textual verified location as a fallback; do not require geocoding for a complaint to be accepted.
- PostgreSQL is primary; SQLite remains a test/local fallback only where features permit. Do not silently imply SQLite covers PostGIS behavior.

## Schema coverage tracking

Requirement coverage and tests are mapped in `REQUIREMENTS_TRACEABILITY.md`. This file describes the target and current state; no schema migration has been run as part of this review-first step.
