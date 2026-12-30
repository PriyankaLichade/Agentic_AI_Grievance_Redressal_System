const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ?? "http://localhost:8001";

export type Draft = {
  draft_id: string;
  status: string;
  original_text: string;
  current_text: string;
  language: string;
  english_text: string | null;
  category_id: string | null;
  description: string | null;
  location: {
    value: string | null;
    verified: boolean;
    status: string;
    locality?: string | null;
    taluka?: string | null;
    pincode?: string | null;
    pincode_status?: string | null;
    landmark?: string | null;
  } | null;
  urgency: string | null;
  missing_details: string[];
  candidate_issues: Array<{
    category_id: string | null;
    description: string | null;
    location: string | null;
  }>;
  selected_issue_index: number | null;
  confidence: number | null;
  safety_flags: string[];
  emergency_number: number | null;
  llm_failed: boolean;
  question: string | null;
  questions_asked: string[];
  structured_data: {
    category_ids?: string[];
    category_name?: string | null;
    language_code?: "mr" | "hi" | "en" | "mixed" | "unknown";
    incident_datetime?: {
      date?: string | null;
      time?: string | null;
      approximate?: boolean;
    };
    urgency_reason?: string | null;
    question_field?: string | null;
    field_answers?: Record<string, string | number | boolean>;
    status?: "collecting" | "ready_for_confirmation" | "confirmed";
  };
  field_attempts: Record<string, number>;
};

export type VoiceTranscription = {
  transcript: string;
  language: string | null;
  confidence: number | null;
};

export type StartDraftResponse = {
  access_token: string;
  draft: Draft;
};

export type ConfirmResponse = {
  reference_no: string;
  ticket_access_token: string;
  status: string;
  decision: string;
  already_confirmed: boolean;
};

export type CitizenUser = {
  id: number;
  email: string;
  display_name: string;
  role: "citizen";
};

export type CitizenSession = {
  access_token: string;
  token_type: "bearer";
  expires_at: string;
  user: CitizenUser;
};

export type CitizenComplaint = {
  id: number;
  reference_no: string;
  title: string;
  summary: string;
  category_id: string | null;
  status: string;
  department_id: string | null;
  department_name: string | null;
  priority: string | null;
  due_at: string | null;
  location: { value?: string | null; verified?: boolean } | null;
  created_at: string;
  timeline: Array<{ action: string; timestamp: string }>;
  attachments: ComplaintAttachment[];
};

export type ComplaintAttachment = {
  id: number;
  filename: string;
  media_type: string;
  size_bytes: number;
  created_at: string;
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
  role: "officer" | "supervisor";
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
};

export type ActionApproval = {
  reference_no: string;
  category_id: string | null;
  department_id: string | null;
  sensitive: boolean;
  status: "PENDING";
  reason: string;
  requested_at: string;
};

export type OfficerCaseDetail = {
  reference_no: string;
  status: string;
  original_text: string;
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
    proposal_text: string;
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
  attachments: ComplaintAttachment[];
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
  transcribeVoice: async (audio: Blob, language: string) => {
    const form = new FormData();
    const extension = audio.type.includes("mp4") ? "mp4" : "webm";
    form.set("file", audio, `complaint.${extension}`);
    const languageCode = {
      English: "en",
      Hindi: "hi",
      Marathi: "mr",
    }[language];
    if (languageCode) form.set("language", languageCode);
    const response = await fetch(`${API_BASE}/api/intake/voice`, {
      method: "POST",
      body: form,
      cache: "no-store",
    });
    const body = await response.json();
    if (!response.ok) {
      throw new Error(body.detail ?? "Audio transcription could not be completed.");
    }
    return body as VoiceTranscription;
  },
  registerCitizen: (email: string, password: string, displayName: string) =>
    request<CitizenUser>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password, display_name: displayName }),
    }),
  loginCitizen: (email: string, password: string) =>
    request<CitizenSession>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  citizenMe: (token: string) =>
    request<CitizenUser>("/api/auth/me", { method: "GET" }, token),
  logoutCitizen: (token: string) =>
    request<{ status: string }>("/api/auth/logout", { method: "POST" }, token),
  myComplaints: (token: string) =>
    request<CitizenComplaint[]>("/api/complaints", { method: "GET" }, token),
  uploadComplaintAttachment: async (referenceNo: string, token: string, file: File) => {
    const form = new FormData();
    form.set("file", file);
    const response = await fetch(
      `${API_BASE}/api/complaints/${encodeURIComponent(referenceNo)}/attachments`,
      { method: "POST", headers: { Authorization: `Bearer ${token}` }, body: form, cache: "no-store" },
    );
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail ?? "The attachment could not be uploaded.");
    return body as ComplaintAttachment;
  },
  downloadCitizenAttachment: async (referenceNo: string, attachmentId: number, token: string) => {
    const response = await fetch(
      `${API_BASE}/api/complaints/${encodeURIComponent(referenceNo)}/attachments/${attachmentId}/content`,
      { headers: { Authorization: `Bearer ${token}` }, cache: "no-store" },
    );
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail ?? "The attachment could not be downloaded.");
    }
    return response.blob();
  },
  downloadOfficerAttachment: async (referenceNo: string, attachmentId: number, token: string) => {
    const response = await fetch(
      `${API_BASE}/officer/cases/${encodeURIComponent(referenceNo)}/attachments/${attachmentId}/content`,
      { headers: { Authorization: `Bearer ${token}` }, cache: "no-store" },
    );
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail ?? "The attachment could not be downloaded.");
    }
    return response.blob();
  },
  extractOfficerAttachmentText: (referenceNo: string, attachmentId: number, token: string) =>
    request<{ attachment_id: number; text: string; empty: boolean }>(
      `/officer/cases/${encodeURIComponent(referenceNo)}/attachments/${attachmentId}/ocr`,
      { method: "POST" },
      token,
    ),
  startDraft: (text: string, language: string, citizenToken?: string) =>
    request<StartDraftResponse>("/intake/drafts", {
      method: "POST",
      body: JSON.stringify({ text, language }),
    }, citizenToken),
  getDraft: (draftId: string, token: string) =>
    request<{ draft: Draft }>(
      `/intake/drafts/${encodeURIComponent(draftId)}`,
      { method: "GET" },
      token,
    ),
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
  officerApprovals: (token: string) =>
    request<ActionApproval[]>("/officer/approvals", { method: "GET" }, token),
  resolveApproval: (
    referenceNo: string,
    token: string,
    decision: "APPROVE" | "REJECT",
    assignee?: string,
    reason?: string,
  ) =>
    request<{ reference_no: string; status: string; action_state: string | null }>(
      `/officer/approvals/${encodeURIComponent(referenceNo)}/resolve`,
      {
        method: "POST",
        body: JSON.stringify({ decision, assignee, reason }),
      },
      token,
    ),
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
  retryOutbox: (eventId: number, token: string) =>
    request<{ status: string; attempts: number; last_error: string | null }>(
      `/officer/outbox/${eventId}/retry`,
      { method: "POST" },
      token,
    ),
};
