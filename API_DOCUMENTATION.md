# AI_Redressable_Intelligence_System API Inventory and Target

## Current API

The FastAPI application is in `backend/app/main.py`; OpenAPI is provided by FastAPI. Current routes are:

| Current route | Function | Main auth/data |
|---|---|---|
| `GET /health` | Health status | Public |
| `GET /categories`, `GET /departments` | Configured categories/departments | Public |
| `POST /policy/evaluate` | Policy dry run and audit | Public request; stores audit |
| `POST /intake/drafts` | Start conversational draft | Returns private draft token |
| `GET /intake/drafts/{draft_id}` | Retrieve a private draft and structured details | Draft token |
| `POST /intake/drafts/{draft_id}/reply` | Add intake detail | Draft token |
| `PUT /intake/drafts/{draft_id}` | Edit draft | Draft token |
| `POST /intake/drafts/{draft_id}/confirm` | Confirm complaint and create reference | Draft token |
| `POST /api/intake/voice` | Transcribe an in-memory audio recording | Multipart audio; Groq Whisper credential |
| `POST /intake/drafts/{draft_id}/cancel` | Cancel draft | Draft token |
| `GET /intake/tickets/{reference_no}/track` | Private tracking | Ticket capability token |
| `POST /intake/tickets/{reference_no}/resolution/confirm` | Confirm proposal | Ticket token |
| `POST /intake/tickets/{reference_no}/resolution/dispute` | Dispute/reopen | Ticket token |
| `POST /officer/auth/login`, `POST /officer/auth/logout` | Officer/supervisor session | Credentials/Bearer session |
| `GET /officer/cases`, `GET /officer/cases/{reference_no}` | Officer work queue/detail | Officer role |
| `GET /officer/approvals`, `POST /officer/approvals/{reference_no}/resolve` | Review and approve/reject pending Action Agent routing requests | Supervisor only |
| `POST /officer/cases/{reference_no}/duplicate/group`, `/duplicate/ungroup` | Incident grouping | Authorized officer |
| `GET /officer/cases/{reference_no}/memory` | Similar historical cases | Officer role |
| `GET /officer/sla/clock`, `POST /officer/sla/test-clock`, `POST /officer/sla/run`, `GET /officer/sla/alerts` | SLA monitor and alerts | Officer/supervisor depending action |
| `POST /officer/sla/alerts/{alert_id}/acknowledge`, `/escalate` | Acknowledge/escalate | Authorized officer |
| `GET /officer/recurrence`, `POST /officer/recurrence/{signal_id}/acknowledge` | Recurring issue signals | Officer role |
| `POST /officer/cases/{reference_no}/reassign`, `/claim`, `/start-work`, `/category`, `/resolution`, `/close` | Officer lifecycle operations | Role-checked officer/supervisor |
| `POST /officer/outbox/{event_id}/retry` | Retry failed simulated outbound event | Supervisor |

The precise decorators and request/response schemas are defined in `main.py`; this table summarizes the inspected API surface. Current API tests include `backend/tests/test_intake.py`, `test_policy_api.py`, and `test_officer_workflow.py`.

Citizen account routes now include `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`, `POST /api/auth/logout`, and authenticated `GET /api/complaints` plus `GET /api/complaints/{reference_no}`. Citizen sessions use HS256 JWTs backed by revocable database sessions. Draft creation may include that bearer token; the existing draft/ticket capability tokens remain supported. Account complaint lookup returns 404 for another citizen's complaint.

## Target API additions

Add routes consistent with existing versioning/naming and maintain backward compatibility:

- `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`, `POST /api/auth/logout` for citizen accounts (and document existing officer auth compatibility).
- Complaint resources for account-scoped create/list/detail/update/timeline plus attachment upload, additional evidence, dispute and eligible reopen. Existing `/intake/*` routes remain supported during migration.
- `POST /api/ai/analyze`, `GET /api/ai/executions/{id}`, `GET /api/ai/recommendations/{complaint_id}` for workflow invocation/readback; public invocation must not bypass lifecycle authorization.
- Officer queue/detail, assignment/routing correction, information request, evidence review, status/resolution and approval decision APIs.
- Senior administrator analytics, departments/routing configuration, SLA/escalations, audit logs and agent performance endpoints.

Every route must declare request/response schemas, caller role/ownership, side effects, audit behavior, and corresponding test. Do not return placeholder analytics or claim external notification delivery when the adapter is simulated.

## API conventions for implementation

- Use Pydantic validation and structured error responses; retain non-enumerating private ticket lookup behavior.
- Use authenticated account scope for citizen records and department scope for officers; administrator access is explicit.
- Make retries/actions idempotent where state changes or outbound work can repeat.
- Include complaint reference, status timeline, assigned department, SLA deadline, and safe AI summary in the appropriate views.
- Keep direct identifiers out of observability payloads and avoid returning evidence/storage secrets.
- Document adapter states (`available`, `not configured`, `failed`) for voice/OCR/notifications rather than returning fake success.

## API verification matrix

Requirement-to-route-to-model-to-test mapping is maintained in `REQUIREMENTS_TRACEABILITY.md`. The API has not been changed as part of this plan-first audit.
