"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";

import {
  api,
  CaseMemoryMatch,
  DepartmentTask,
  HotspotAnalysis,
  OfficerCase,
  OfficerCaseDetail,
  OfficerSession,
  RecurrenceSignal,
  SlaAlert,
} from "../lib/api";

const SESSION_KEY = "district-grievance-officer";

export default function OfficerPage() {
  const [session, setSession] = useState<OfficerSession | null>(null);
  const [cases, setCases] = useState<OfficerCase[]>([]);
  const [slaAlerts, setSlaAlerts] = useState<SlaAlert[]>([]);
  const [recurrenceSignals, setRecurrenceSignals] = useState<RecurrenceSignal[]>([]);
  const [departmentTasks, setDepartmentTasks] = useState<DepartmentTask[]>([]);
  const [hotspots, setHotspots] = useState<HotspotAnalysis[]>([]);
  const [policyJson, setPolicyJson] = useState("");
  const [evidenceFile, setEvidenceFile] = useState<File | null>(null);
  const [testClockEnabled, setTestClockEnabled] = useState(false);
  const [testClockValue, setTestClockValue] = useState("");
  const [selected, setSelected] = useState<OfficerCaseDetail | null>(null);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [departmentId, setDepartmentId] = useState("");
  const [assignee, setAssignee] = useState("");
  const [categoryId, setCategoryId] = useState("");
  const [resolutionText, setResolutionText] = useState("");
  const [candidateReference, setCandidateReference] = useState("");
  const [memoryMatches, setMemoryMatches] = useState<CaseMemoryMatch[] | null>(null);
  const [memoryMessage, setMemoryMessage] = useState("");
  const [memoryMode, setMemoryMode] = useState<
    "E5_EMBEDDING" | "LEXICAL_FALLBACK" | ""
  >("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const saved = sessionStorage.getItem(SESSION_KEY);
    if (!saved) return;
    try {
      const restored = JSON.parse(saved) as OfficerSession;
      setSession(restored);
      void refreshQueue(restored.access_token, restored.role);
      void refreshOperations(restored.access_token);
    } catch {
      sessionStorage.removeItem(SESSION_KEY);
      setError("The saved officer session was invalid. Please sign in again.");
    }
  }, []);

  async function refreshQueue(
    token: string,
    role: OfficerSession["role"] = session?.role ?? "officer",
  ) {
    try {
      const nextCases = await api.officerCases(token);
      setCases(nextCases);
      if (!selected && nextCases.length > 0) {
        const firstAccessible = nextCases.find(
          (item) =>
            ["supervisor", "senior_officer", "administrator"].includes(role) ||
            (!item.sensitive && !item.identity_hiding),
        );
        if (firstAccessible) {
          await loadCase(firstAccessible.reference_no, token);
        }
      }
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to load the officer queue.",
      );
    }
  }

  async function refreshOperations(token: string) {
    try {
      const [clock, sla, recurrence, hotspotsResult] = await Promise.all([
        api.slaClock(token),
        api.slaAlerts(token),
        api.recurrenceSignals(token),
        api.hotspots(token),
      ]);
      setTestClockEnabled(clock.enabled);
      if (clock.frozen_at) {
        setTestClockValue(clock.frozen_at.slice(0, 16));
      }
      setSlaAlerts(sla.alerts);
      setRecurrenceSignals(recurrence);
      setHotspots(hotspotsResult);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to load SLA and recurrence status.",
      );
    }
  }

  async function loadCase(referenceNo: string, token = session?.access_token) {
    if (!token) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const detail = await api.officerCase(referenceNo, token);
      setSelected(detail);
      setDepartmentId(detail.assignment.department_id ?? "");
      setAssignee(detail.assignment.assignee ?? "");
      setCategoryId(detail.category_id ?? "");
      setResolutionText(detail.resolution?.proposal_text ?? "");
      setCandidateReference(detail.duplicate?.matched_reference ?? "");
      if (token) {
        const taskResult = await api.departmentTasks(referenceNo, token);
        setDepartmentTasks(taskResult.tasks);
      }
      setMemoryMatches(null);
      setMemoryMessage("");
      setMemoryMode("");
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to load this case.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function signIn(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const authenticated = await api.officerLogin(username, password);
      sessionStorage.setItem(SESSION_KEY, JSON.stringify(authenticated));
      setSession(authenticated);
      setPassword("");
      await refreshQueue(authenticated.access_token, authenticated.role);
      await refreshOperations(authenticated.access_token);
    } catch (requestError) {
      setError(
        requestError instanceof Error ? requestError.message : "Unable to sign in.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function signOut() {
    if (!session) return;
    setBusy(true);
    try {
      await api.officerLogout(session.access_token);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to end the server session.",
      );
    } finally {
      sessionStorage.removeItem(SESSION_KEY);
      setSession(null);
      setSelected(null);
      setCases([]);
      setSlaAlerts([]);
      setRecurrenceSignals([]);
      setBusy(false);
    }
  }

  async function runAction(action: () => Promise<unknown>, success: string) {
    if (!session || !selected) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await action();
      await refreshQueue(session.access_token, session.role);
      await refreshOperations(session.access_token);
      await loadCase(selected.reference_no, session.access_token);
      setNotice(success);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The action could not be completed.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function runOperationalAction(
    action: () => Promise<unknown>,
    success: string,
  ) {
    if (!session) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await action();
      await refreshOperations(session.access_token);
      setNotice(success);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The action could not be completed.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function findSimilarCases() {
    if (!session || !selected || busy) return;
    setBusy(true);
    setError("");
    setMemoryMatches(null);
    setMemoryMessage("");
    setMemoryMode("");
    try {
      const result = await api.caseMemory(selected.reference_no, session.access_token);
      setMemoryMatches(result.matches);
      setMemoryMessage(result.message);
      setMemoryMode(result.matching_mode);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to search case memory.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function setTestClock(enabled: boolean) {
    if (
      !session ||
      !["supervisor", "senior_officer", "administrator"].includes(session.role)
    ) return;
    const frozenAt = enabled
      ? new Date(testClockValue).toISOString()
      : undefined;
    await runOperationalAction(
      () => api.setSlaClock(session.access_token, enabled, frozenAt),
      enabled ? "SLA test clock enabled." : "SLA test clock disabled.",
    );
  }

  if (!session) {
    return (
      <main className="mx-auto min-h-screen max-w-xl px-4 py-10 sm:px-6">
        <Link className="text-sm font-semibold text-emerald-800 underline" href="/">
          ← Citizen intake
        </Link>
        <section className="mt-5 rounded-3xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
          <p className="text-sm font-semibold uppercase tracking-wide text-emerald-800">
            Officer workspace
          </p>
          <h1 className="mt-2 text-2xl font-bold">Sign in</h1>
          <p className="mt-2 text-sm leading-6 text-slate-600">
            Use the officer or supervisor account configured by your administrator.
          </p>
          <form className="mt-6 space-y-4" onSubmit={signIn}>
            <label className="block text-sm font-semibold">
              Username
              <input
                autoComplete="username"
                className="mt-1.5 w-full rounded-xl border border-slate-300 px-3 py-3 font-normal"
                onChange={(event) => setUsername(event.target.value)}
                required
                value={username}
              />
            </label>
            <label className="block text-sm font-semibold">
              Password
              <input
                autoComplete="current-password"
                className="mt-1.5 w-full rounded-xl border border-slate-300 px-3 py-3 font-normal"
                onChange={(event) => setPassword(event.target.value)}
                required
                type="password"
                value={password}
              />
            </label>
            <button
              className="w-full rounded-xl bg-emerald-800 px-4 py-3 font-semibold text-white disabled:opacity-50 sm:w-auto"
              disabled={busy}
              type="submit"
            >
              {busy ? "Signing in…" : "Sign in"}
            </button>
          </form>
          {error && (
            <p aria-live="polite" className="mt-4 rounded-xl bg-red-50 p-3 text-sm text-red-800">
              {error}
            </p>
          )}
        </section>
      </main>
    );
  }

  return (
    <main className="mx-auto min-h-screen max-w-7xl px-4 py-6 sm:px-6 sm:py-10">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <Link className="text-sm font-semibold text-emerald-800 underline" href="/">
            ← Citizen intake
          </Link>
          <h1 className="mt-2 text-2xl font-bold">Officer case queue</h1>
          <p className="mt-1 text-sm text-slate-600">
            Signed in as {session.username} ({session.role})
          </p>
        </div>

        <button
          className="rounded-xl border border-slate-300 px-4 py-2 text-sm font-semibold"
          disabled={busy}
          onClick={signOut}
          type="button"
        >
          Sign out
        </button>
      </header>

      {(error || notice) && (
        <p
          aria-live="polite"
          className={`mt-4 rounded-xl p-3 text-sm ${
            error ? "bg-red-50 text-red-800" : "bg-emerald-50 text-emerald-900"
          }`}
        >
          {error || notice}
        </p>
      )}

      {testClockEnabled && (
        <aside
          aria-live="polite"
          className="mt-5 rounded-2xl border border-amber-400 bg-amber-50 p-4 text-sm font-semibold text-amber-950"
        >
          TEST CLOCK ACTIVE — SLA and recurrence timing is simulated, not real time.
        </aside>
      )}

      <div className="mt-5 grid gap-4 xl:grid-cols-3">
        <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-bold">SLA alerts ({slaAlerts.length})</h2>
            {["supervisor", "senior_officer", "administrator"].includes(session.role) && (
              <button
                className="text-xs font-semibold text-emerald-800 underline"
                disabled={busy}
                onClick={() =>
                  void runOperationalAction(
                    () => api.runSlaMonitor(session.access_token),
                    "SLA and recurrence monitor completed.",
                  )
                }
                type="button"
              >
                Run monitor
              </button>
            )}
          </div>
          <div className="mt-3 max-h-64 space-y-2 overflow-y-auto">
            {slaAlerts.length === 0 && (
              <p className="text-sm text-slate-500">No at-risk or breached cases.</p>
            )}
            {slaAlerts.map((alert) => (
              <article className="rounded-xl bg-slate-50 p-3 text-sm" key={alert.id}>
                <p className="font-semibold">
                  {alert.risk_state.replaceAll("_", " ")} · {alert.reference_no}
                </p>
                <p className="text-xs text-slate-600">
                  {alert.stage.replaceAll("_", " ")} · {alert.elapsed_days.toFixed(1)} /{" "}
                  {alert.expected_days.toFixed(1)} days · sample{" "}
                  {alert.historical_sample_size} · load {alert.officer_load}
                </p>
                <div className="mt-2 flex gap-3 text-xs">
                  {!alert.acknowledged_at && (
                    <button
                      className="font-semibold text-emerald-800 underline"
                      disabled={busy}
                      onClick={() =>
                        void runOperationalAction(
                          () => api.acknowledgeSla(alert.id, session.access_token),
                          "SLA alert acknowledged.",
                        )
                      }
                      type="button"
                    >
                      Acknowledge
                    </button>
                  )}
                  {!alert.escalated_at && (
                    <button
                      className="font-semibold text-rose-800 underline"
                      disabled={busy}
                      onClick={() =>
                        void runOperationalAction(
                          () => api.escalateSla(alert.id, session.access_token),
                          "SLA alert escalated.",
                        )
                      }
                      type="button"
                    >
                      Escalate
                    </button>
                  )}
                  {alert.acknowledged_at && (
                    <span className="text-slate-500">Acknowledged by {alert.acknowledged_by}</span>
                  )}
                  {alert.escalated_at && (
                    <span className="text-slate-500">Escalated by {alert.escalated_by}</span>
                  )}
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <h2 className="font-bold">Recurrence signals ({recurrenceSignals.length})</h2>
          <div className="mt-3 max-h-64 space-y-2 overflow-y-auto">
            {recurrenceSignals.length === 0 && (
              <p className="text-sm text-slate-500">
                No recurring pattern across distinct incidents.
              </p>
            )}
            {recurrenceSignals.map((signal) => (
              <article className="rounded-xl bg-slate-50 p-3 text-sm" key={signal.id}>
                <p className="font-semibold">
                  {signal.category_id} · {signal.location}
                </p>
                <p className="text-xs text-slate-600">
                  {signal.incident_count} distinct incidents ({signal.case_count} reports)
                  · {signal.period_start} to {signal.period_end}
                </p>
                {!signal.acknowledged_at ? (
                  <button
                    className="mt-2 text-xs font-semibold text-emerald-800 underline"
                    disabled={busy}
                    onClick={() =>
                      void runOperationalAction(
                        () =>
                          api.acknowledgeRecurrence(signal.id, session.access_token),
                        "Recurrence signal acknowledged.",
                      )
                    }
                    type="button"
                  >
                    Acknowledge recurrence
                  </button>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    Acknowledged by {signal.acknowledged_by}
                  </p>
                )}
              </article>
            ))}
          </div>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-bold">Recurring hotspots ({hotspots.length})</h2>
            {(session.role === "supervisor" || session.role === "senior_officer") && (
              <button
                className="text-xs font-semibold text-emerald-800 underline"
                disabled={busy}
                onClick={() =>
                  void runOperationalAction(
                    () => api.refreshHotspots(session.access_token),
                    "Hotspot analysis refreshed.",
                  )
                }
                type="button"
              >
                Refresh analysis
              </button>
            )}
          </div>
          <div className="mt-3 max-h-64 space-y-2 overflow-y-auto">
            {hotspots.length === 0 ? (
              <p className="text-sm text-slate-500">No recurring hotspot findings yet.</p>
            ) : hotspots.map((hotspot) => (
              <article className="rounded-xl bg-slate-50 p-3 text-sm" key={hotspot.id}>
                <p className="font-semibold">{hotspot.category_id} · {hotspot.location}</p>
                <p className="mt-1 text-xs text-slate-600">
                  {hotspot.incident_count} incidents · confidence {Math.round(hotspot.confidence * 100)}%
                </p>
                <p className="mt-1 text-xs text-slate-600">{hotspot.recommendation}</p>
                <p className="mt-1 text-xs text-amber-800">{hotspot.uncertainty}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <h2 className="font-bold">
            SLA test clock {testClockEnabled ? "(ACTIVE)" : "(OFF)"}
          </h2>
          <p className="mt-1 text-xs leading-5 text-slate-600">
            Supervisor-only simulation. Advancing this clock does not change real case dates.
          </p>
          {["supervisor", "senior_officer", "administrator"].includes(session.role) && (
            <div className="mt-3 space-y-3">
              <label className="block text-xs font-semibold">
                Simulated current time
                <input
                  className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-2 text-sm font-normal"
                  onChange={(event) => setTestClockValue(event.target.value)}
                  type="datetime-local"
                  value={testClockValue}
                />
              </label>
              <div className="flex flex-wrap gap-2">
                <button
                  className="rounded-lg bg-amber-700 px-3 py-2 text-xs font-semibold text-white disabled:opacity-50"
                  disabled={busy || !testClockValue}
                  onClick={() => void setTestClock(true)}
                  type="button"
                >
                  Activate / advance test clock
                </button>
                {testClockEnabled && (
                  <button
                    className="rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold disabled:opacity-50"
                    disabled={busy}
                    onClick={() => void setTestClock(false)}
                    type="button"
                  >
                    Return to real time
                  </button>
                )}
              </div>
            </div>
          )}
        </section>
      </div>

      <div className="mt-6 grid gap-5 lg:grid-cols-[minmax(320px,0.85fr)_minmax(0,1.4fr)]">
        <section className="rounded-3xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-lg font-bold">Open cases ({cases.length})</h2>
            <button
              className="text-sm font-semibold text-emerald-800 underline"
              disabled={busy}
              onClick={() => void refreshQueue(session.access_token)}
              type="button"
            >
              Refresh
            </button>
          </div>
          <div className="mt-4 space-y-3">
            {cases.length === 0 && (
              <p className="rounded-xl bg-slate-50 p-4 text-sm text-slate-600">
                No open cases are currently in the queue.
              </p>
            )}
            {cases.map((item) => (
              <button
                aria-pressed={selected?.reference_no === item.reference_no}
                className={`w-full rounded-2xl border p-4 text-left ${
                  selected?.reference_no === item.reference_no
                    ? "border-emerald-700 bg-emerald-50"
                    : "border-slate-200 hover:border-emerald-400"
                }`}
                key={item.reference_no}
                onClick={() => void loadCase(item.reference_no)}
                type="button"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="break-all font-semibold">{item.reference_no}</span>
                  <span className="rounded-full bg-slate-100 px-2 py-1 text-xs">
                    {item.status.replaceAll("_", " ")}
                  </span>
                </div>
                <p className="mt-2 text-sm text-slate-700">{item.summary}</p>
                <p className="mt-1 text-xs text-slate-500">
                  {item.identity_hiding ? "Identity Protected" : item.summary_label}
                  {" · "}
                  {item.sentiment} · {item.priority} · SLA{" "}
                  {item.sla_days_left === null ? "unknown" : `${item.sla_days_left} days`}
                  {" · "}
                  <span className={item.sla_state === "BREACHED" ? "font-bold text-rose-700" : item.sla_state === "AT_RISK" ? "font-bold text-amber-700" : ""}>
                    {item.sla_state.replaceAll("_", " ")}
                  </span>
                  {" · history sample "}
                  {item.sla_historical_sample_size}
                </p>
                <p className="mt-2 text-xs text-slate-600">
                  Policy: {item.policy_gate_reason}
                </p>
              </button>
            ))}
          </div>
        </section>

        <section className="min-w-0 rounded-3xl border border-slate-200 bg-white p-4 shadow-sm sm:p-6">
          {!selected && (
            <p className="rounded-xl bg-slate-50 p-4 text-sm text-slate-600">
              Select a case to inspect its authorized details and take action.
            </p>
          )}
          {selected && (
            <div className="space-y-6">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wide text-emerald-800">
                  {selected.status.replaceAll("_", " ")}
                  {selected.sensitive ? " · Sensitive" : ""}
                  {selected.identity_hiding ? " · Identity Protected" : ""}
                </p>
                <h2 className="mt-1 break-all text-xl font-bold">
                  {selected.reference_no}
                </h2>
                <p className="mt-2 text-sm text-slate-600">
                  {selected.policy_gate_reason} · Confidence{" "}
                  {selected.confidence === null
                    ? "unavailable"
                    : `${Math.round(selected.confidence * 100)}%`}
                </p>
                <p className="mt-1 text-xs text-slate-600">
                  SLA {selected.sla.risk_state.replaceAll("_", " ")} ·{" "}
                  {selected.sla.elapsed_days === null
                    ? "elapsed unknown"
                    : `${selected.sla.elapsed_days.toFixed(1)} days elapsed`}
                  {" / "}
                  {selected.sla.expected_days === null
                    ? "target unknown"
                    : `${selected.sla.expected_days.toFixed(1)} day target`}
                  {" · historical sample "}
                  {selected.sla.historical_sample_size} · officer load{" "}
                  {selected.sla.officer_load}
                </p>
              </div>

              <section className="rounded-2xl border border-slate-200 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="font-semibold">Linked department tasks</h3>
                  {session.role !== "officer" && (
                    <button
                      className="text-xs font-semibold text-emerald-800 underline"
                      disabled={busy}
                      onClick={() =>
                        void runAction(
                          () =>
                            api.createDepartmentTask(
                              selected.reference_no,
                              session.access_token,
                              {
                                department_id: departmentId || "D001",
                                title: "Coordinate required repair work",
                                owner: assignee || "Duty Officer",
                                due_at: new Date(Date.now() + 2 * 86400000).toISOString(),
                                depends_on_task_id: null,
                                priority: "NORMAL",
                              },
                            ),
                          "Linked department task created.",
                        )
                      }
                      type="button"
                    >
                      Add task
                    </button>
                  )}
                </div>
                {departmentTasks.length === 0 ? (
                  <p className="mt-2 text-sm text-slate-500">No linked department tasks.</p>
                ) : (
                  <div className="mt-3 space-y-2">
                    {departmentTasks.map((task) => (
                      <article className="rounded-xl bg-slate-50 p-3 text-sm" key={task.id}>
                        <p className="font-semibold">{task.title}</p>
                        <p className="text-xs text-slate-600">
                          {task.department_id} · {task.owner} · {task.status}
                          {task.depends_on_task_id
                            ? ` · waits for task ${task.depends_on_task_id}`
                            : " · can start"}
                        </p>
                        {task.status === "READY" && (
                          <button
                            className="mt-2 text-xs font-semibold text-emerald-800 underline"
                            disabled={busy}
                            onClick={() =>
                              void runAction(
                                () =>
                                  api.completeDepartmentTask(
                                    selected.reference_no,
                                    task.id,
                                    session.access_token,
                                  ),
                                "Department task completed.",
                              )
                            }
                            type="button"
                          >
                            Mark complete
                          </button>
                        )}
                      </article>
                    ))}
                  </div>
                )}
              </section>

              <section className="rounded-2xl border border-slate-200 p-4">
                <h3 className="font-semibold">Repair evidence</h3>
                <input
                  accept="image/*"
                  className="mt-2 block w-full text-sm"
                  onChange={(event) => setEvidenceFile(event.target.files?.[0] ?? null)}
                  type="file"
                />
                <button
                  className="mt-2 rounded-lg border border-emerald-800 px-3 py-2 text-sm font-semibold text-emerald-900 disabled:opacity-50"
                  disabled={busy || !evidenceFile}
                  onClick={() => {
                    if (!evidenceFile) return;
                    void runAction(
                      async () => {
                        const base64 = await new Promise<string>((resolve, reject) => {
                          const reader = new FileReader();
                          reader.onload = () => resolve(String(reader.result));
                          reader.onerror = () => reject(reader.error);
                          reader.readAsDataURL(evidenceFile);
                        });
                        await api.uploadEvidence(
                          selected.reference_no,
                          session.access_token,
                          {
                            evidence_type: "OFFICER_AFTER",
                            file_name: evidenceFile.name,
                            mime_type: evidenceFile.type,
                            payload: base64,
                            gps_lat: null,
                            gps_lon: null,
                            captured_at: new Date().toISOString(),
                          },
                        );
                      },
                      "Evidence uploaded and awaiting comparison.",
                    );
                  }}
                  type="button"
                >
                  Upload after-photo
                </button>
              </section>

              {(session.role === "supervisor" ||
                session.role === "senior_officer" ||
                session.role === "administrator") && (
                <section className="rounded-2xl border border-slate-200 p-4">
                  <h3 className="font-semibold">Live policy update (V2/V3/V4)</h3>
                  <textarea
                    aria-label="Policy JSON"
                    className="mt-2 min-h-32 w-full rounded-lg border border-slate-300 p-3 font-mono text-xs"
                    onChange={(event) => setPolicyJson(event.target.value)}
                    placeholder='{"version":"V2","department_assignments":{},"required_fields":["description","location"],"order":"V2"}'
                    value={policyJson}
                  />
                  <button
                    className="mt-2 rounded-lg bg-emerald-800 px-3 py-2 text-sm font-semibold text-white disabled:opacity-50"
                    disabled={busy || !policyJson.trim()}
                    onClick={() => {
                      try {
                        const payload = JSON.parse(policyJson) as Record<string, unknown>;
                        void runOperationalAction(
                          () => api.activatePolicy(payload, session.access_token),
                          "Policy activation processed.",
                        );
                      } catch {
                        setError("Policy JSON is invalid.");
                      }
                    }}
                    type="button"
                  >
                    Validate and activate
                  </button>
                </section>
              )}

              {selected.status === "SUBMITTED" && (
                <button
                  className="rounded-lg bg-emerald-800 px-4 py-2 text-sm font-semibold text-white disabled:opacity-50"
                  disabled={busy || (selected.sensitive && !["supervisor", "senior_officer", "administrator"].includes(session.role))}
                  onClick={() =>
                    void runAction(
                      () => api.claimCase(selected.reference_no, session.access_token),
                      "Case claimed and work started.",
                    )
                  }
                  type="button"
                >
                  Take case and start work
                </button>
              )}
              {selected.status === "ASSIGNED" && (
                <button
                  className="rounded-lg bg-emerald-800 px-4 py-2 text-sm font-semibold text-white disabled:opacity-50"
                  disabled={busy || (selected.sensitive && !["supervisor", "senior_officer", "administrator"].includes(session.role))}
                  onClick={() =>
                    void runAction(
                      () =>
                        api.startCaseWork(
                          selected.reference_no,
                          session.access_token,
                        ),
                      "Case moved to in progress.",
                    )
                  }
                  type="button"
                >
                  Start work
                </button>
              )}

              <section className="rounded-2xl border border-slate-200 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="font-semibold">Duplicate report assessment</h3>
                  {selected.duplicate && (
                    <span className="rounded-full bg-slate-100 px-2 py-1 text-xs font-semibold">
                      {selected.duplicate.status.replaceAll("_", " ")}
                    </span>
                  )}
                </div>
                {selected.duplicate ? (
                  <>
                    <p className="mt-2 text-xs font-bold uppercase text-slate-600">
                      Matching: {selected.duplicate.matching_mode.replaceAll("_", " ")}
                      {selected.duplicate.model_name &&
                        ` · ${selected.duplicate.model_name}`}
                    </p>
                    <p className="mt-2 text-sm text-slate-700">
                      {selected.duplicate.reason}
                    </p>
                    <p className="mt-1 text-xs text-slate-500">
                      Score {selected.duplicate.score.toFixed(2)} · meaning{" "}
                      {selected.duplicate.meaning_score.toFixed(2)} · location{" "}
                      {selected.duplicate.location_score.toFixed(2)} · time{" "}
                      {selected.duplicate.time_score.toFixed(2)} · Incident{" "}
                      {selected.duplicate.incident_id}
                    </p>
                    {selected.duplicate.matched_reference && (
                      <p className="mt-1 text-xs text-slate-600">
                        Candidate report: {selected.duplicate.matched_reference}
                      </p>
                    )}
                    {["SUGGESTED", "OFFICER_REVIEW"].includes(
                      selected.duplicate.status,
                    ) && (
                      <div className="mt-3 flex flex-wrap gap-2">
                        <input
                          aria-label="Candidate reference to group with"
                          className="min-w-48 flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm"
                          onChange={(event) =>
                            setCandidateReference(event.target.value)
                          }
                          placeholder="Candidate reference number"
                          value={candidateReference}
                        />
                        <button
                          className="rounded-lg border border-emerald-800 px-3 py-2 text-sm font-semibold text-emerald-900 disabled:opacity-50"
                          disabled={busy || !candidateReference.trim()}
                          onClick={() =>
                            void runAction(
                              () =>
                                api.groupDuplicate(
                                  selected.reference_no,
                                  candidateReference.trim(),
                                  session.access_token,
                                ),
                              "Reports grouped into one incident.",
                            )
                          }
                          type="button"
                        >
                          Group as duplicate
                        </button>
                      </div>
                    )}
                    {selected.duplicate.status === "GROUPED" && (
                      <button
                        className="mt-3 rounded-lg border border-rose-700 px-3 py-2 text-sm font-semibold text-rose-800 disabled:opacity-50"
                        disabled={busy}
                        onClick={() =>
                          void runAction(
                            () =>
                              api.ungroupDuplicate(
                                selected.reference_no,
                                session.access_token,
                              ),
                            "Report separated into its own incident.",
                          )
                        }
                        type="button"
                      >
                        Ungroup report
                      </button>
                    )}
                  </>
                ) : (
                  <p className="mt-2 text-sm text-slate-500">
                    No duplicate assessment is available.
                  </p>
                )}
              </section>

              <section className="rounded-2xl border border-slate-200 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="font-semibold">Case memory</h3>
                  <button
                    className="text-sm font-semibold text-emerald-800 underline disabled:opacity-50"
                    disabled={busy}
                    onClick={() => void findSimilarCases()}
                    type="button"
                  >
                    Search similar history
                  </button>
                </div>
                {memoryMessage && (
                  <p className="mt-2 text-sm text-slate-600">{memoryMessage}</p>
                )}
                {memoryMode === "LEXICAL_FALLBACK" && (
                  <p className="mt-2 rounded-lg bg-amber-50 p-2 text-xs font-semibold text-amber-900">
                    LEXICAL FALLBACK — suggestions only; duplicate auto-grouping is disabled.
                  </p>
                )}
                {memoryMatches && memoryMatches.length > 0 && (
                  <div className="mt-3 space-y-3">
                    {memoryMatches.map((match) => (
                      <article
                        className="rounded-xl bg-slate-50 p-3 text-sm"
                        key={`${match.source_type}-${match.case_id}`}
                      >
                        <div className="flex flex-wrap justify-between gap-2">
                          <h4 className="font-semibold">
                            {match.case_id} · {match.source_type}
                          </h4>
                          <span className="text-xs text-slate-500">
                            Score {match.score.toFixed(2)}
                          </span>
                        </div>
                        <p className="mt-1 text-xs text-slate-600">
                          Why matched: {match.why_matched}
                        </p>
                        <p className="mt-2">
                          <span className="font-semibold">Resolution:</span>{" "}
                          {match.resolution}
                        </p>
                        <p className="mt-1 text-xs text-slate-600">
                          Days taken: {match.days_taken ?? "unknown"} · Feedback:{" "}
                          {match.feedback}
                        </p>
                      </article>
                    ))}
                  </div>
                )}
                {memoryMessage.includes("excluded") && (
                  <p className="mt-2 text-xs font-semibold text-amber-800">
                    Protected complaint — historical case memory is restricted.
                  </p>
                )}
              </section>

              <section>
                <h3 className="font-semibold">Original complaint</h3>
                {selected.original_text === null ? (
                  <p className="mt-2 rounded-xl bg-amber-50 p-4 text-sm leading-6 text-amber-900">
                    Identity protected. Complaint details are restricted to authorized roles.
                  </p>
                ) : (
                  <p className="mt-2 whitespace-pre-wrap rounded-xl bg-slate-50 p-4 text-sm leading-6">
                    {selected.original_text}
                  </p>
                )}
              </section>

              {["supervisor", "senior_officer", "administrator"].includes(session.role) && selected.status !== "CLOSED" && (
                <section className="grid gap-4 rounded-2xl border border-slate-200 p-4 sm:grid-cols-2">
                  <label className="text-sm font-semibold">
                    Change category (re-runs policy)
                    <select
                      className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-normal"
                      onChange={(event) => setCategoryId(event.target.value)}
                      value={categoryId}
                    >
                      <option value="">Select category</option>
                      {selected.categories.map((item) => (
                        <option key={item.category_id} value={item.category_id}>
                          {item.category} — {item.subcategory}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button
                    className="self-end rounded-lg border border-emerald-800 px-3 py-2 text-sm font-semibold text-emerald-900 disabled:opacity-50"
                    disabled={busy || !categoryId || categoryId === selected.category_id}
                    onClick={() =>
                      void runAction(
                        () =>
                          api.changeCategory(
                            selected.reference_no,
                            session.access_token,
                            categoryId,
                          ),
                        "Category updated and policy re-evaluated.",
                      )
                    }
                    type="button"
                  >
                    Update category
                  </button>
                  <label className="text-sm font-semibold">
                    Department
                    <select
                      className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-normal"
                      onChange={(event) => setDepartmentId(event.target.value)}
                      value={departmentId}
                    >
                      <option value="">Select department</option>
                      {selected.departments.map((item) => (
                        <option key={item.department_id} value={item.department_id}>
                          {item.department_name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="text-sm font-semibold">
                    Assignee
                    <input
                      className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 font-normal"
                      onChange={(event) => setAssignee(event.target.value)}
                      value={assignee}
                    />
                  </label>
                  <button
                    className="rounded-lg border border-emerald-800 px-3 py-2 text-sm font-semibold text-emerald-900 disabled:opacity-50 sm:col-span-2 sm:justify-self-start"
                    disabled={busy || !departmentId || !assignee.trim()}
                    onClick={() =>
                      void runAction(
                        () =>
                          api.reassignCase(
                            selected.reference_no,
                            session.access_token,
                            departmentId,
                            assignee,
                          ),
                        "Case reassigned.",
                      )
                    }
                    type="button"
                  >
                    Reassign case
                  </button>
                </section>
              )}

              {selected.status !== "CLOSED" && (
                <section>
                  <label className="block text-sm font-semibold">
                    Proposed resolution
                    <textarea
                      className="mt-1.5 min-h-24 w-full rounded-xl border border-slate-300 px-3 py-2 font-normal"
                      onChange={(event) => setResolutionText(event.target.value)}
                      value={resolutionText}
                    />
                  </label>
                  <button
                    className="mt-2 rounded-lg bg-emerald-800 px-4 py-2 text-sm font-semibold text-white disabled:opacity-50"
                    disabled={
                      busy ||
                      !resolutionText.trim() ||
                      !["ASSIGNED", "IN_PROGRESS", "REOPENED"].includes(selected.status) ||
                      (selected.sensitive && !["supervisor", "senior_officer", "administrator"].includes(session.role))
                    }
                    onClick={() =>
                      void runAction(
                        () =>
                          api.proposeResolution(
                            selected.reference_no,
                            session.access_token,
                            resolutionText,
                          ),
                        "Resolution sent for citizen review.",
                      )
                    }
                    type="button"
                  >
                    Propose resolution
                  </button>
                  {selected.resolution && (
                    <p className="mt-2 text-sm text-slate-600">
                      Citizen response: {selected.resolution.citizen_decision}
                    </p>
                  )}
                  {selected.resolution?.citizen_decision === "CONFIRMED" && (
                    <button
                      className="mt-3 rounded-lg border border-emerald-800 px-4 py-2 text-sm font-semibold text-emerald-900 disabled:opacity-50"
                      disabled={busy}
                      onClick={() =>
                        void runAction(
                          () => api.closeCase(selected.reference_no, session.access_token),
                          "Case closed after citizen confirmation.",
                        )
                      }
                      type="button"
                    >
                      Close confirmed case
                    </button>
                  )}
                </section>
              )}

              <section>
                <h3 className="font-semibold">Outbound actions</h3>
                <ul className="mt-2 space-y-2 text-sm">
                  {selected.outbox.length === 0 && (
                    <li className="text-slate-500">No outbound events recorded.</li>
                  )}
                  {selected.outbox.map((event) => (
                    <li className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-slate-50 p-3" key={event.id}>
                      <span>
                        {event.event_type.replaceAll("_", " ")}: {event.status} ·{" "}
                        {event.attempts} attempt(s)
                        {event.last_error ? ` · ${event.last_error}` : ""}
                      </span>
                      {event.status === "FAILED" && ["supervisor", "senior_officer", "administrator"].includes(session.role) && (
                        <button
                          className="font-semibold text-emerald-800 underline"
                          disabled={busy}
                          onClick={() =>
                            void runAction(
                              () => api.retryOutbox(event.id, session.access_token),
                              "Outbox delivery retried.",
                            )
                          }
                          type="button"
                        >
                          Retry
                        </button>
                      )}
                    </li>
                  ))}
                </ul>
              </section>

              <section>
                <h3 className="font-semibold">Audit timeline</h3>
                <ol className="mt-2 space-y-2 border-l border-slate-200 pl-4 text-sm">
                  {selected.audit_timeline.map((entry, index) => (
                    <li key={`${entry.timestamp}-${entry.action}-${index}`}>
                      <p className="font-semibold">
                        {entry.action} · {entry.actor}
                      </p>
                      <p className="text-slate-600">{entry.reasoning}</p>
                      <time className="text-xs text-slate-500">
                        {new Date(entry.timestamp).toLocaleString()}
                      </time>
                    </li>
                  ))}
                </ol>
              </section>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
