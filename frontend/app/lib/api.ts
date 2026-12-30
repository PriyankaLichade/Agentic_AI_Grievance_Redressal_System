const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ?? "http://localhost:8001";

export type Draft = {
  draft_id: string;
  status: string;
  original_text: string;
  current_text: string;
  evidence?: string | null;
  language: string;
  english_text: string | null;
  category_id: string | null;
  description: string | null;
  location: {
    value: string | null;
    verified: boolean;
    status: string;
  } | null;
  urgency: string | null;
  missing_details: string[];
  candidate_issues: Array<{
    category_id: string | null;
    description: string | null;
    location: string | null;
    evidence?: string | null;
  }>;
  selected_issue_index: number | null;
  confidence: number | null;
  human_review_required?: boolean;
  safety_flags: string[];
  emergency_number: number | null;
  llm_failed: boolean;
  question: string | null;
  questions_asked: string[];
};

export type StartDraftResponse = {
  access_token: string;
  draft: Draft;
  submission_id?: string;
  drafts?: Array<{ access_token: string; draft: Draft }>;
};

export type ConfirmResponse = {
  reference_no: string;
  ticket_access_token: string;
  status: string;
  decision: string;
  already_confirmed: boolean;
};

export type TicketStatus = {
  reference_no: string;
  status: string;
  category_id: string | null;
  decision: string;
  urgency: string | null;
  sensitive: boolean;
  location_verified: boolean;
  created_at: string;
  proposal_text: string | null;
  citizen_decision: string | null;
};

export type OfficerSession = {
  access_token: string;
  token_type: string;
  expires_at: string;
  username: string;
  role: "officer" | "supervisor" | "senior_officer" | "administrator";
};

export type OfficerCase = {
  reference_no: string;
  summary: string;
  summary_label: string;
  sentiment: string;
  confidence: number | null;
  policy_gate_reason: string;
  priority: string;
  sla_days_left: number | null;
  sla_state: "ON_TRACK" | "AT_RISK" | "BREACHED";
  sla_historical_sample_size: number;
  sla_expected_days: number | null;
  status: string;
  sensitive: boolean;
  identity_hiding: boolean;
};

export type OfficerCaseDetail = {
  reference_no: string;
  status: string;
  original_text: string | null;
  language: string;
  category_id: string | null;
  sensitive: boolean;
  identity_hiding: boolean;
  location: Record<string, unknown> | null;
  confidence: number | null;
  policy_decision: string;
  policy_gate_reason: string;
  assignment: {
    department_id: string | null;
    assignee: string | null;
    priority: string;
    sla_days: number | null;
  };
  categories: Array<{
    category_id: string;
    category: string;
    subcategory: string;
  }>;
  departments: Array<{ department_id: string; department_name: string }>;
  resolution: {
    proposal_text: string | null;
    citizen_decision: string;
    revision: number;
  } | null;
  duplicate: {
    status: string;
    incident_id: number;
    matching_mode: "E5_EMBEDDING" | "LEXICAL_FALLBACK" | "LEGACY_UNKNOWN";
    model_name: string | null;
    matched_reference: string | null;
    score: number;
    meaning_score: number;
    location_score: number;
    time_score: number;
    location_verified: boolean;
    reason: string;
  } | null;
  sla_alerts: Array<{
    id: number;
    stage: string;
    risk_state: "AT_RISK" | "BREACHED";
    elapsed_days: number;
    expected_days: number;
    historical_sample_size: number;
    officer_load: number;
    acknowledged_by: string | null;
    acknowledged_at: string | null;
    escalated_by: string | null;
    escalated_at: string | null;
  }>;
  sla: {
    risk_state: "ON_TRACK" | "AT_RISK" | "BREACHED" | "UNKNOWN";
    elapsed_days: number | null;
    expected_days: number | null;
    historical_sample_size: number;
    officer_load: number;
  };
  audit_timeline: Array<{
    actor: string;
    action: string;
    reasoning: string;
    timestamp: string;
  }>;
  outbox: Array<{
    id: number;
    event_type: string;
    status: string;
    attempts: number;
    last_error: string | null;
    sent_at: string | null;
  }>;
};

export type CaseMemoryMatch = {
  case_id: string;
  source_type: string;
  score: number;
  semantic_score: number;
  matching_mode: "E5_EMBEDDING" | "LEXICAL_FALLBACK";
  model_name: string | null;
  why_matched: string;
  resolution: string;
  days_taken: number | null;
  feedback: string;
};

export type SlaAlert = {
  id: number;
  reference_no: string;
  stage: string;
  risk_state: "AT_RISK" | "BREACHED";
  elapsed_days: number;
  expected_days: number;
  historical_sample_size: number;
  officer_load: number;
  acknowledged_by: string | null;
  acknowledged_at: string | null;
  escalated_by: string | null;
  escalated_at: string | null;
};

export type RecurrenceSignal = {
  id: number;
  category_id: string;
  location: string;
  period_start: string;
  period_end: string;
  case_count: number;
  incident_count: number;
  acknowledged_by: string | null;
  acknowledged_at: string | null;
};

export type DepartmentTask = {
  id: number;
  department_id: string;
  title: string;
  owner: string;
  status: string;
  priority: string;
  due_at: string | null;
  depends_on_task_id: number | null;
  completed_at: string | null;
  can_start: boolean;
};

export type HotspotAnalysis = {
  id: number;
  category_id: string;
  location: string;
  incident_count: number;
  supporting_case_ids: string[];
  possible_root_causes: string[];
  confidence: number;
  uncertainty: string;
  recommendation: string;
  period_start: string;
  period_end: string;
};

async function request<T>(
  path: string,
  options: RequestInit = {},
  token?: string,
): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body) headers.set("Content-Type", "application/json");
  if (token) headers.set("Authorization", `Bearer ${token}`);

  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
    cache: "no-store",
  });
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.detail ?? "The request could not be completed.");
  }
  return body as T;
}

export const api = {
  startDraft: (text: string, language: string) =>
    request<StartDraftResponse>("/intake/drafts", {
      method: "POST",
      body: JSON.stringify({ text, language }),
    }),
  reply: (draftId: string, token: string, text: string) =>
    request<{ draft: Draft }>(
      `/intake/drafts/${encodeURIComponent(draftId)}/reply`,
      { method: "POST", body: JSON.stringify({ text }) },
      token,
    ),
  edit: (draftId: string, token: string, text: string) =>
    request<{ draft: Draft }>(
      `/intake/drafts/${encodeURIComponent(draftId)}`,
      { method: "PUT", body: JSON.stringify({ text }) },
      token,
    ),
  confirm: (draftId: string, token: string) =>
    request<ConfirmResponse>(
      `/intake/drafts/${encodeURIComponent(draftId)}/confirm`,
      { method: "POST" },
      token,
    ),
  cancel: (draftId: string, token: string) =>
    request<{ draft_id: string; status: string }>(
      `/intake/drafts/${encodeURIComponent(draftId)}/cancel`,
      { method: "POST" },
      token,
    ),
  track: (referenceNo: string, token: string) =>
    request<TicketStatus>(
      `/intake/tickets/${encodeURIComponent(referenceNo)}/track`,
      { method: "GET" },
      token,
    ),
  confirmResolution: (referenceNo: string, token: string) =>
    request<{ reference_no: string; status: string; citizen_decision: string }>(
      `/intake/tickets/${encodeURIComponent(referenceNo)}/resolution/confirm`,
      { method: "POST" },
      token,
    ),
  disputeResolution: (referenceNo: string, token: string) =>
    request<{ reference_no: string; status: string; citizen_decision: string }>(
      `/intake/tickets/${encodeURIComponent(referenceNo)}/resolution/dispute`,
      { method: "POST" },
      token,
    ),
  officerLogin: (username: string, password: string) =>
    request<OfficerSession>("/officer/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),
  officerLogout: (token: string) =>
    request<{ status: string }>("/officer/auth/logout", { method: "POST" }, token),
  officerCases: (token: string) =>
    request<OfficerCase[]>("/officer/cases", { method: "GET" }, token),
  officerCase: (referenceNo: string, token: string) =>
    request<OfficerCaseDetail>(
      `/officer/cases/${encodeURIComponent(referenceNo)}`,
      { method: "GET" },
      token,
    ),
  caseMemory: (referenceNo: string, token: string) =>
    request<{
      matches: CaseMemoryMatch[];
      message: string;
      matching_mode: "E5_EMBEDDING" | "LEXICAL_FALLBACK";
      model_name: string | null;
      reindexed: boolean;
    }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/memory`,
      { method: "GET" },
      token,
    ),
  groupDuplicate: (
    referenceNo: string,
    candidateReference: string,
    token: string,
  ) =>
    request<{ status: string; score: number }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/duplicate/group`,
      {
        method: "POST",
        body: JSON.stringify({ candidate_reference: candidateReference }),
      },
      token,
    ),
  ungroupDuplicate: (referenceNo: string, token: string) =>
    request<{ status: string; incident_id: number }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/duplicate/ungroup`,
      { method: "POST" },
      token,
    ),
  slaClock: (token: string) =>
    request<{
      label: "TEST CLOCK";
      enabled: boolean;
      frozen_at: string | null;
      effective_now: string;
    }>("/officer/sla/clock", { method: "GET" }, token),
  setSlaClock: (token: string, enabled: boolean, frozenAt?: string) =>
    request<{
      label: "TEST CLOCK";
      enabled: boolean;
      frozen_at: string | null;
      effective_now: string;
    }>(
      "/officer/sla/test-clock",
      {
        method: "POST",
        body: JSON.stringify({
          enabled,
          frozen_at: enabled ? frozenAt : null,
        }),
      },
      token,
    ),
  runSlaMonitor: (token: string) =>
    request<{ alerts_created: number; recurrence_signals: number; effective_now: string }>(
      "/officer/sla/run",
      { method: "POST" },
      token,
    ),
  slaAlerts: (token: string) =>
    request<{ label: string | null; alerts: SlaAlert[] }>(
      "/officer/sla/alerts",
      { method: "GET" },
      token,
    ),
  acknowledgeSla: (alertId: number, token: string) =>
    request<{ alert_id: number }>(
      `/officer/sla/alerts/${alertId}/acknowledge`,
      { method: "POST" },
      token,
    ),
  escalateSla: (alertId: number, token: string) =>
    request<{ alert_id: number }>(
      `/officer/sla/alerts/${alertId}/escalate`,
      { method: "POST" },
      token,
    ),
  recurrenceSignals: (token: string) =>
    request<RecurrenceSignal[]>("/officer/recurrence", { method: "GET" }, token),
  acknowledgeRecurrence: (signalId: number, token: string) =>
    request<{ signal_id: number }>(
      `/officer/recurrence/${signalId}/acknowledge`,
      { method: "POST" },
      token,
    ),
  reassignCase: (
    referenceNo: string,
    token: string,
    departmentId: string,
    assignee: string,
  ) =>
    request<{ status: string }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/reassign`,
      {
        method: "POST",
        body: JSON.stringify({ department_id: departmentId, assignee }),
      },
      token,
    ),
  claimCase: (referenceNo: string, token: string) =>
    request<{
      reference_no: string;
      status: string;
      department_id: string;
      assignee: string;
    }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/claim`,
      { method: "POST" },
      token,
    ),
  startCaseWork: (referenceNo: string, token: string) =>
    request<{ reference_no: string; status: string }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/start-work`,
      { method: "POST" },
      token,
    ),
  changeCategory: (referenceNo: string, token: string, categoryId: string) =>
    request<{ decision: string; category_id: string }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/category`,
      {
        method: "POST",
        body: JSON.stringify({ category_id: categoryId }),
      },
      token,
    ),
  proposeResolution: (referenceNo: string, token: string, proposalText: string) =>
    request<{ status: string; citizen_decision: string }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/resolution`,
      { method: "POST", body: JSON.stringify({ proposal_text: proposalText }) },
      token,
    ),
  closeCase: (referenceNo: string, token: string) =>
    request<{ status: string }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/close`,
      { method: "POST" },
      token,
    ),
  activePolicy: (token: string) =>
    request<{ active: boolean; version: string | null; payload: Record<string, unknown> }>(
      "/admin/policies/active",
      { method: "GET" },
      token,
    ),
  activatePolicy: (payload: Record<string, unknown>, token: string) =>
    request<{ version: string; message: string }>(
      "/admin/policies/activate",
      { method: "POST", body: JSON.stringify({ payload }) },
      token,
    ),
  policyHistory: (token: string) =>
    request<{ policies: unknown[]; audit: unknown[] }>(
      "/admin/policies/history",
      { method: "GET" },
      token,
    ),
  departmentTasks: (referenceNo: string, token: string) =>
    request<{ tasks: DepartmentTask[]; transfers: unknown[] }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/tasks`,
      { method: "GET" },
      token,
    ),
  createDepartmentTask: (
    referenceNo: string,
    token: string,
    payload: {
      department_id: string;
      title: string;
      owner: string;
      due_at: string;
      depends_on_task_id: number | null;
      priority: string;
    },
  ) =>
    request<{ task_id: number; status: string }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/tasks`,
      { method: "POST", body: JSON.stringify(payload) },
      token,
    ),
  transferDepartmentTask: (
    referenceNo: string,
    taskId: number,
    token: string,
    payload: { to_department_id: string; reason: string; progress_made: boolean },
  ) =>
    request<{ task_id: number; status: string }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/tasks/${taskId}/transfer`,
      { method: "POST", body: JSON.stringify(payload) },
      token,
    ),
  completeDepartmentTask: (referenceNo: string, taskId: number, token: string) =>
    request<{ task_id: number; status: string }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/tasks/${taskId}/complete`,
      { method: "POST" },
      token,
    ),
  evidenceHistory: (referenceNo: string, token: string) =>
    request<{ evidence: unknown[]; comparisons: unknown[] }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/evidence`,
      { method: "GET" },
      token,
    ),
  uploadEvidence: (
    referenceNo: string,
    token: string,
    payload: {
      evidence_type: string;
      file_name: string;
      mime_type: string;
      payload: string;
      gps_lat: number | null;
      gps_lon: number | null;
      captured_at: string | null;
    },
  ) =>
    request<{ evidence_id: number; assessment: string }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/evidence`,
      { method: "POST", body: JSON.stringify(payload) },
      token,
    ),
  compareEvidence: (
    referenceNo: string,
    token: string,
    payload: { original_evidence_id: number; submitted_evidence_id: number },
  ) =>
    request<Record<string, unknown>>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/evidence/compare`,
      { method: "POST", body: JSON.stringify(payload) },
      token,
    ),
  hotspots: (token: string) =>
    request<HotspotAnalysis[]>("/officer/hotspots", { method: "GET" }, token),
  refreshHotspots: (token: string) =>
    request<HotspotAnalysis[]>(
      "/officer/hotspots/analyze",
      { method: "POST" },
      token,
    ),
  registerPendingSubmission: (
    idempotencyKey: string,
    citizenId: string,
    ownerToken: string,
    payload: Record<string, unknown>,
  ) =>
    request<{ idempotency_key: string; status: string; reference_no: string | null }>(
      "/intake/pending-submissions",
      {
        method: "POST",
        body: JSON.stringify({
          idempotency_key: idempotencyKey,
          citizen_id: citizenId,
          owner_token: ownerToken,
          payload,
        }),
      },
    ),
  retryPendingSubmission: (idempotencyKey: string, ownerToken: string) =>
    request<{ idempotency_key: string; status: string; reference_no: string | null }>(
      `/intake/pending-submissions/${encodeURIComponent(idempotencyKey)}/retry`,
      {
        method: "POST",
        body: JSON.stringify({ owner_token: ownerToken }),
      },
    ),
  retryOutbox: (eventId: number, token: string) =>
    request<{ status: string; attempts: number; last_error: string | null }>(
      `/officer/outbox/${eventId}/retry`,
      { method: "POST" },
      token,
    ),
};
