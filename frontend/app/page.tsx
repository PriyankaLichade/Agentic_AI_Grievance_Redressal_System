"use client";

import Link from "next/link";
import { FormEvent, useEffect, useRef, useState } from "react";

import { api, Draft } from "./lib/api";

type ChatMessage = { role: "citizen" | "assistant"; text: string };
type PendingSubmission = {
  idempotency_key: string;
  owner_token?: string;
  citizen_id: string;
  payload: Record<string, unknown>;
};
type SavedDraft = {
  token: string;
  draft: Draft;
  messages: ChatMessage[];
  confirmPending?: boolean;
  ticket?: { reference: string; token: string };
  submissionId?: string;
  relatedDrafts?: SavedDraft[];
};

const STORAGE_KEY = "district-grievance-draft";
const PENDING_KEY = "district-grievance-pending";

function createSecureToken(): string | null {
  const cryptoProvider = globalThis.crypto;
  if (!cryptoProvider?.getRandomValues) return null;
  const bytes = cryptoProvider.getRandomValues(new Uint8Array(32));
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export default function HomePage() {
  const [language, setLanguage] = useState("English");
  const [text, setText] = useState("");
  const [draft, setDraft] = useState<Draft | null>(null);
  const [draftToken, setDraftToken] = useState("");
  const [relatedDrafts, setRelatedDrafts] = useState<SavedDraft[]>([]);
  const [relatedInputs, setRelatedInputs] = useState<Record<string, string>>({});
  const [submissionId, setSubmissionId] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [editing, setEditing] = useState(false);
  const [editText, setEditText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [ticket, setTicket] = useState<{ reference: string; token: string } | null>(
    null,
  );
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) {
      const value = JSON.parse(saved) as SavedDraft;
      setDraft(value.draft);
      setDraftToken(value.token);
      setMessages(value.messages);
      setRelatedDrafts(value.relatedDrafts ?? []);
      setSubmissionId(value.submissionId ?? "");
    }
    const savedTicket = localStorage.getItem("district-grievance-ticket");
    if (savedTicket) {
      const value = JSON.parse(savedTicket) as { reference: string; token: string };
      setTicket(value);
    }
  }, []);

  useEffect(() => {
    async function retryPending() {
      if (!navigator.onLine) return;
      const queue = JSON.parse(
        localStorage.getItem(PENDING_KEY) ?? "[]",
      ) as PendingSubmission[];
      const remaining = [];
      for (const item of queue) {
        try {
          const ownerToken = item.owner_token ?? createSecureToken();
          if (!ownerToken) {
            remaining.push(item);
            continue;
          }
          item.owner_token = ownerToken;
          localStorage.setItem(PENDING_KEY, JSON.stringify(queue));
          await api.registerPendingSubmission(
            item.idempotency_key,
            item.citizen_id,
            ownerToken,
            item.payload,
          );
          await api.retryPendingSubmission(item.idempotency_key, ownerToken);
        } catch {
          remaining.push(item);
        }
      }
      localStorage.setItem(PENDING_KEY, JSON.stringify(remaining));
      const savedDraft = localStorage.getItem(STORAGE_KEY);
      if (savedDraft) {
        const value = JSON.parse(savedDraft) as SavedDraft;
        let nextDraft = value.draft;
        let nextRelatedDrafts = value.relatedDrafts ?? [];
        let nextTicket: { reference: string; token: string } | undefined;
        if (value.confirmPending && value.draft.status === "DRAFT") {
          try {
            const result = await api.confirm(value.draft.draft_id, value.token);
            nextTicket = {
              reference: result.reference_no,
              token: result.ticket_access_token,
            };
            localStorage.setItem(
              "district-grievance-ticket",
              JSON.stringify(nextTicket),
            );
            nextDraft = { ...value.draft, status: "CONFIRMED" };
          } catch {
            setError("Your confirmation is saved and will retry when connected.");
          }
        }
        for (const related of nextRelatedDrafts) {
          if (!related.confirmPending || related.draft.status !== "DRAFT") continue;
          try {
            const result = await api.confirm(related.draft.draft_id, related.token);
            const relatedTicket = {
              reference: result.reference_no,
              token: result.ticket_access_token,
            };
            related.ticket = relatedTicket;
            related.draft = { ...related.draft, status: "CONFIRMED" };
            related.confirmPending = false;
          } catch {
            setError("A saved report confirmation will retry when connected.");
          }
        }
        if (nextTicket) setTicket(nextTicket);
        setDraft(nextDraft);
        setRelatedDrafts(nextRelatedDrafts);
        localStorage.setItem(
          STORAGE_KEY,
          JSON.stringify({
            ...value,
            draft: nextDraft,
            relatedDrafts: nextRelatedDrafts,
            confirmPending:
              value.confirmPending && nextDraft.status === "DRAFT",
          }),
        );
      }
    }
    window.addEventListener("online", retryPending);
    void retryPending();
    return () => window.removeEventListener("online", retryPending);
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, draft?.question]);

  function saveDraft(
    nextDraft: Draft,
    token = draftToken,
    nextMessages = messages,
    nextRelatedDrafts = relatedDrafts,
    nextSubmissionId = submissionId,
  ) {
    setDraft(nextDraft);
    setDraftToken(token);
    setMessages(nextMessages);
    setRelatedDrafts(nextRelatedDrafts);
    setSubmissionId(nextSubmissionId);
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        draft: nextDraft,
        token,
        messages: nextMessages,
        relatedDrafts: nextRelatedDrafts,
        submissionId: nextSubmissionId,
      }),
    );
  }

  function saveRelatedDrafts(nextRelatedDrafts: SavedDraft[]) {
    setRelatedDrafts(nextRelatedDrafts);
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) {
      const value = JSON.parse(saved) as SavedDraft;
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ ...value, relatedDrafts: nextRelatedDrafts }),
      );
    }
  }

  async function queuePendingSubmission(message: string): Promise<boolean> {
    const idempotencyKey = createSecureToken();
    const ownerToken = createSecureToken();
    if (!idempotencyKey || !ownerToken) {
      setError("Secure offline submission is not available in this browser.");
      return false;
    }
    const queue = JSON.parse(
      localStorage.getItem(PENDING_KEY) ?? "[]",
    ) as PendingSubmission[];
    const payload = { text: message, language };
    queue.push({
      idempotency_key: idempotencyKey,
      owner_token: ownerToken,
      citizen_id: "citizen-browser",
      payload,
    });
    localStorage.setItem(PENDING_KEY, JSON.stringify(queue));
    if (navigator.onLine) {
      try {
        await api.registerPendingSubmission(
          idempotencyKey,
          "citizen-browser",
          ownerToken,
          payload,
        );
      } catch {
        setError("The complaint is saved on this device and will retry when connected.");
        return true;
      }
    }
    setError("You are offline. The complaint is saved and will be submitted once connectivity returns.");
    return true;
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = text.trim();
    if (!message || busy) return;
    setBusy(true);
    setError("");
    try {
      if (!draft) {
        const result = await api.startDraft(message, language);
        const group = result.drafts && result.drafts.length > 0
          ? result.drafts
          : [{ draft: result.draft, access_token: result.access_token }];
        const messagesFor = (issue: Draft): ChatMessage[] => [
          { role: "citizen", text: message },
          ...(issue.question
            ? [{ role: "assistant" as const, text: issue.question }]
            : []),
        ];
        const primary = group[0];
        if (!primary) {
          throw new Error("The intake service did not return a grievance draft.");
        }
        const otherDrafts: SavedDraft[] = group.slice(1).map((item) => ({
          draft: item.draft,
          token: item.access_token,
          messages: messagesFor(item.draft),
        }));
        saveDraft(
          primary.draft,
          primary.access_token,
          messagesFor(primary.draft),
          otherDrafts,
          result.submission_id ?? "",
        );
      } else {
        const result = await api.reply(draft.draft_id, draftToken, message);
        const nextMessages = [...messages, { role: "citizen" as const, text: message }];
        if (result.draft.question) {
          nextMessages.push({ role: "assistant", text: result.draft.question });
        }
        saveDraft(result.draft, draftToken, nextMessages);
      }
      setText("");
    } catch (requestError) {
      if (!navigator.onLine) {
        const queued = await queuePendingSubmission(message);
        if (queued) setText("");
        setBusy(false);
        return;
      }
      setError(
        requestError instanceof Error ? requestError.message : "Please try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function saveEdit() {
    if (!draft || busy) return;
    setBusy(true);
    setError("");
    try {
      const result = await api.edit(draft.draft_id, draftToken, editText);
      const nextMessages: ChatMessage[] = [
        { role: "citizen", text: editText },
        ...(result.draft.question
          ? [{ role: "assistant" as const, text: result.draft.question }]
          : []),
      ];
      saveDraft(result.draft, draftToken, nextMessages);
      setEditing(false);
    } catch (requestError) {
      setError(
        requestError instanceof Error ? requestError.message : "Please try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function confirmDraft() {
    if (!draft || busy) return;
    setBusy(true);
    setError("");
    try {
      const result = await api.confirm(draft.draft_id, draftToken);
      localStorage.setItem(
        "district-grievance-ticket",
        JSON.stringify({
          reference: result.reference_no,
          token: result.ticket_access_token,
        }),
      );
      setTicket({ reference: result.reference_no, token: result.ticket_access_token });
      const confirmedDraft = { ...draft, status: "CONFIRMED" };
      saveDraft(confirmedDraft);
    } catch (requestError) {
      if (!navigator.onLine) {
        const saved = localStorage.getItem(STORAGE_KEY);
        const value = saved ? JSON.parse(saved) as SavedDraft : {
          draft,
          token: draftToken,
          messages,
          relatedDrafts,
          submissionId,
        };
        localStorage.setItem(
          STORAGE_KEY,
          JSON.stringify({ ...value, confirmPending: true }),
        );
        setError("Your confirmation is saved and will retry when connected.");
        setBusy(false);
        return;
      }
      setError(
        requestError instanceof Error ? requestError.message : "Please try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function cancelDraft() {
    if (!draft || busy) return;
    setBusy(true);
    setError("");
    try {
      await api.cancel(draft.draft_id, draftToken);
      saveDraft({ ...draft, status: "CANCELLED" });
      setEditing(false);
    } catch (requestError) {
      setError(
        requestError instanceof Error ? requestError.message : "Please try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function startNewComplaint() {
    if (busy) return;
    const openRelatedDrafts = relatedDrafts.filter(
      (item) => item.draft.status === "DRAFT",
    );
    if (draft?.status === "DRAFT" || openRelatedDrafts.length > 0) {
      if (!window.confirm("Discard this draft and start a new complaint?")) return;
      setBusy(true);
      setError("");
      try {
        if (draft?.status === "DRAFT") {
          await api.cancel(draft.draft_id, draftToken);
        }
        for (const item of openRelatedDrafts) {
          await api.cancel(item.draft.draft_id, item.token);
        }
      } catch (requestError) {
        setError(
          requestError instanceof Error ? requestError.message : "Please try again.",
        );
        return;
      } finally {
        setBusy(false);
      }
    }
    localStorage.removeItem(STORAGE_KEY);
    setDraft(null);
    setDraftToken("");
    setRelatedDrafts([]);
    setRelatedInputs({});
    setSubmissionId("");
    setMessages([]);
    setText("");
    setError("");
    setTicket(null);
    setEditing(false);
  }

  async function replyToRelatedDraft(item: SavedDraft) {
    const reply = (relatedInputs[item.draft.draft_id] ?? "").trim();
    if (!reply || busy || item.draft.status !== "DRAFT") return;
    setBusy(true);
    setError("");
    try {
      const result = await api.reply(item.draft.draft_id, item.token, reply);
      const nextMessages: ChatMessage[] = [
        ...item.messages,
        { role: "citizen", text: reply },
        ...(result.draft.question
          ? [{ role: "assistant" as const, text: result.draft.question }]
          : []),
      ];
      saveRelatedDrafts(
        relatedDrafts.map((current) =>
          current.draft.draft_id === item.draft.draft_id
            ? { ...current, draft: result.draft, messages: nextMessages }
            : current,
        ),
      );
      setRelatedInputs((current) => ({
        ...current,
        [item.draft.draft_id]: "",
      }));
    } catch (requestError) {
      setError(
        requestError instanceof Error ? requestError.message : "Please try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function confirmRelatedDraft(item: SavedDraft) {
    if (busy || item.draft.status !== "DRAFT") return;
    setBusy(true);
    setError("");
    try {
      const result = await api.confirm(item.draft.draft_id, item.token);
      const ticketResult = {
        reference: result.reference_no,
        token: result.ticket_access_token,
      };
      saveRelatedDrafts(
        relatedDrafts.map((current) =>
          current.draft.draft_id === item.draft.draft_id
            ? {
                ...current,
                draft: { ...current.draft, status: "CONFIRMED" },
                ticket: ticketResult,
                confirmPending: false,
              }
            : current,
        ),
      );
    } catch (requestError) {
      if (!navigator.onLine) {
        saveRelatedDrafts(
          relatedDrafts.map((current) =>
            current.draft.draft_id === item.draft.draft_id
              ? { ...current, confirmPending: true }
              : current,
          ),
        );
        setError("This report is saved and will be submitted when connected.");
        setBusy(false);
        return;
      }
      setError(
        requestError instanceof Error ? requestError.message : "Please try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function cancelRelatedDraft(item: SavedDraft) {
    if (busy || item.draft.status !== "DRAFT") return;
    setBusy(true);
    setError("");
    try {
      await api.cancel(item.draft.draft_id, item.token);
      saveRelatedDrafts(
        relatedDrafts.map((current) =>
          current.draft.draft_id === item.draft.draft_id
            ? { ...current, draft: { ...current.draft, status: "CANCELLED" } }
            : current,
        ),
      );
    } catch (requestError) {
      setError(
        requestError instanceof Error ? requestError.message : "Please try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  const canSend = !draft || (draft.status === "DRAFT" && !draft.llm_failed);
  const visibleMessages =
    draft?.llm_failed
      ? messages.filter((message) => message.role !== "assistant")
      : messages;

  return (
    <main className="mx-auto flex min-h-screen w-full max-w-3xl flex-col px-4 py-5 sm:px-6 sm:py-10">
      <header className="mb-6 flex items-center justify-between gap-4">
        <div>
          <p className="text-sm font-semibold uppercase tracking-[0.16em] text-emerald-800">
            District grievance support
          </p>
          <h1 className="mt-1 text-2xl font-bold sm:text-3xl">How can we help?</h1>
        </div>
        <Link
          className="rounded-xl px-3 py-2 text-sm font-semibold text-emerald-900 underline-offset-4 hover:underline"
          href="/track"
        >
          Track a report
        </Link>
        <Link
          className="rounded-xl px-3 py-2 text-sm font-semibold text-emerald-900 underline-offset-4 hover:underline"
          href="/officer"
        >
          Officer sign in
        </Link>
        <button
          className="rounded-xl border border-emerald-800 px-3 py-2 text-sm font-semibold text-emerald-900"
          disabled={busy}
          onClick={startNewComplaint}
          type="button"
        >
          New complaint
        </button>
      </header>

      {draft?.emergency_number === 112 && (
        <aside
          aria-live="assertive"
          className="mb-5 rounded-2xl border border-red-300 bg-red-50 p-4 text-red-950"
        >
          <p className="font-bold">Immediate safety concern detected</p>
          <p className="mt-1 text-sm">
            If anyone is in immediate danger, call{" "}
            <a className="font-bold underline" href="tel:112">
              112 now
            </a>
            .
          </p>
        </aside>
      )}

      <section
        aria-label="Grievance chat"
        className="flex min-h-[46vh] flex-1 flex-col rounded-3xl border border-emerald-100 bg-white shadow-sm"
      >
        <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3 sm:px-6">
          <div>
            <p className="font-semibold">Private intake chat</p>
            <p className="text-xs text-slate-500">Your report is not submitted until you confirm.</p>
          </div>
          <label className="flex items-center gap-2 text-sm">
            <span className="sr-only">Preferred language</span>
            <select
              aria-label="Preferred language"
              className="max-w-32 rounded-lg border border-slate-300 bg-white px-2 py-2"
              disabled={Boolean(draft)}
              onChange={(event) => setLanguage(event.target.value)}
              value={language}
            >
              <option>English</option>
              <option>Hindi</option>
              <option>Marathi</option>
              <option>Romanised Hindi/Marathi</option>
            </select>
          </label>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-4 sm:p-6">
          {visibleMessages.length === 0 && !draft && (
            <div className="max-w-xl rounded-2xl rounded-tl-sm bg-emerald-50 p-4 text-sm leading-6 text-slate-800">
              Describe the issue in your own words. You can use English, Hindi,
              Marathi, or romanised text. We will ask one follow-up at a time.
            </div>
          )}
          {visibleMessages.map((message, index) => (
            <div
              className={`flex ${message.role === "citizen" ? "justify-end" : "justify-start"}`}
              key={`${index}-${message.role}`}
            >
              <p
                className={`max-w-[88%] whitespace-pre-wrap rounded-2xl px-4 py-3 text-sm leading-6 ${
                  message.role === "citizen"
                    ? "rounded-br-sm bg-emerald-800 text-white"
                    : "rounded-tl-sm bg-emerald-50 text-slate-800"
                }`}
              >
                {message.text}
              </p>
            </div>
          ))}
          <div ref={scrollRef} />
        </div>

        {canSend && (
          <form className="border-t border-slate-100 p-4 sm:p-6" onSubmit={sendMessage}>
            <label className="sr-only" htmlFor="chat-message">
              {draft?.question ?? "Describe your grievance"}
            </label>
            <div className="flex items-end gap-2">
              <textarea
                className="min-h-12 flex-1 resize-y rounded-xl border border-slate-300 px-3 py-3 text-sm outline-none focus:border-emerald-700 focus:ring-2 focus:ring-emerald-100"
                id="chat-message"
                maxLength={10000}
                onChange={(event) => setText(event.target.value)}
                placeholder={draft?.question ?? "Describe the issue"}
                rows={2}
                value={text}
              />
              <button
                className="rounded-xl bg-emerald-800 px-4 py-3 text-sm font-semibold text-white hover:bg-emerald-900"
                disabled={busy || !text.trim()}
                type="submit"
              >
                {busy ? "Sending…" : "Send"}
              </button>
            </div>
          </form>
        )}
      </section>

      {draft && (
        <section className="mt-5 rounded-3xl border border-slate-200 bg-white p-4 shadow-sm sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="text-sm font-semibold uppercase tracking-wide text-slate-500">
                {draft.status === "CONFIRMED" ? "Submitted report" : "Draft review"}
              </p>
              <h2 className="mt-1 text-xl font-bold">Check the details</h2>
            </div>
            {draft.llm_failed && (
                <div className="rounded-xl bg-amber-50 p-3 text-sm text-amber-950 sm:max-w-sm">
                  Automated intake is unavailable. Your draft is saved; review it
                  and confirm to send it for human review.
                </div>
            )}
          </div>

          {editing ? (
            <div className="mt-4 space-y-3">
              <label className="block text-sm font-medium" htmlFor="edit-text">
                Edit your original report
              </label>
              <textarea
                className="min-h-28 w-full rounded-xl border border-slate-300 p-3 text-sm"
                id="edit-text"
                onChange={(event) => setEditText(event.target.value)}
                value={editText}
              />
              <div className="flex gap-2">
                <button
                  className="rounded-xl bg-emerald-800 px-4 py-2 text-sm font-semibold text-white"
                  disabled={busy || !editText.trim()}
                  onClick={saveEdit}
                  type="button"
                >
                  Save edit
                </button>
                <button
                  className="rounded-xl border border-slate-300 px-4 py-2 text-sm"
                  onClick={() => setEditing(false)}
                  type="button"
                >
                  Keep draft
                </button>
              </div>
            </div>
          ) : (
            <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2">
              <div className="rounded-xl bg-slate-50 p-3 sm:col-span-2">
                <dt className="font-semibold text-slate-600">Your report</dt>
                <dd className="mt-1 whitespace-pre-wrap">{draft.current_text}</dd>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <dt className="font-semibold text-slate-600">English version</dt>
                <dd className="mt-1">{draft.english_text ?? "Not available yet"}</dd>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <dt className="font-semibold text-slate-600">Category</dt>
                <dd className="mt-1">{draft.category_id ?? "No match — human review"}</dd>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <dt className="font-semibold text-slate-600">Location</dt>
                <dd className="mt-1">
                  {draft.location?.value ?? "Not provided"}
                  {draft.location?.status === "unverified" ? " · unverified" : ""}
                </dd>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <dt className="font-semibold text-slate-600">Urgency</dt>
                <dd className="mt-1">{draft.urgency ?? "Not specified"}</dd>
              </div>
            </dl>
          )}

          {draft.question && !draft.llm_failed && (
            <p className="mt-4 rounded-xl bg-blue-50 p-3 text-sm text-blue-950">
              {draft.question}
            </p>
          )}
          {draft.human_review_required && (
            <p className="mt-3 rounded-xl bg-amber-50 p-3 text-sm text-amber-950">
              Some details could not be verified confidently. This report will
              be sent for human review.
            </p>
          )}
          {draft.candidate_issues.length > 1 && draft.selected_issue_index === null && (
            <ol className="mt-3 list-inside list-decimal space-y-1 text-sm text-slate-700">
              {draft.candidate_issues.map((issue, index) => (
                <li key={index}>{issue.description ?? "Issue details need review"}</li>
              ))}
            </ol>
          )}

          {draft.status === "DRAFT" && (
            <div className="mt-5 flex flex-wrap gap-2">
              <button
                className="rounded-xl bg-emerald-800 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-900"
                disabled={
                  busy ||
                  draft.missing_details.some((detail) =>
                    detail.startsWith("policy_required:"),
                  )
                }
                onClick={confirmDraft}
                type="button"
              >
                {busy
                  ? "Submitting…"
                  : draft.llm_failed
                    ? "Confirm & send to officer"
                    : "Confirm & submit"}
              </button>
              <button
                className="rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-semibold hover:bg-slate-50"
                disabled={busy}
                onClick={() => {
                  setEditText(draft.current_text);
                  setEditing(true);
                }}
                type="button"
              >
                Edit
              </button>
              <button
                className="rounded-xl border border-red-200 px-4 py-2.5 text-sm font-semibold text-red-800 hover:bg-red-50"
                disabled={busy}
                onClick={cancelDraft}
                type="button"
              >
                Cancel
              </button>
            </div>
          )}
        </section>
      )}

      {relatedDrafts.length > 0 && (
        <section
          aria-label="Additional independent grievance drafts"
          className="mt-5 space-y-4"
        >
          <h2 className="text-lg font-bold">Other issues from your message</h2>
          {relatedDrafts.map((item) => (
            <article
              className="rounded-3xl border border-slate-200 bg-white p-4 shadow-sm sm:p-6"
              key={item.draft.draft_id}
            >
              <p className="text-sm font-semibold uppercase tracking-wide text-slate-500">
                {item.draft.status === "CONFIRMED"
                  ? "Submitted separate report"
                  : item.draft.status === "CANCELLED"
                    ? "Cancelled separate report"
                    : "Independent draft review"}
              </p>
              <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-2">
                <div className="rounded-xl bg-slate-50 p-3 sm:col-span-2">
                  <dt className="font-semibold text-slate-600">Issue evidence</dt>
                  <dd className="mt-1 whitespace-pre-wrap">
                    {item.draft.evidence ?? item.draft.current_text}
                  </dd>
                </div>
                <div className="rounded-xl bg-slate-50 p-3 sm:col-span-2">
                  <dt className="font-semibold text-slate-600">Original message</dt>
                  <dd className="mt-1 whitespace-pre-wrap">
                    {item.draft.original_text}
                  </dd>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <dt className="font-semibold text-slate-600">English version</dt>
                  <dd className="mt-1">
                    {item.draft.english_text ?? "Not available yet"}
                  </dd>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <dt className="font-semibold text-slate-600">Category</dt>
                  <dd className="mt-1">
                    {item.draft.category_id ?? "No match — human review"}
                  </dd>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <dt className="font-semibold text-slate-600">Location</dt>
                  <dd className="mt-1">
                    {item.draft.location?.value ?? "Not provided"}
                    {item.draft.location?.status === "unverified"
                      ? " · unverified"
                      : ""}
                  </dd>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <dt className="font-semibold text-slate-600">Urgency</dt>
                  <dd className="mt-1">{item.draft.urgency ?? "Not specified"}</dd>
                </div>
              </dl>
              {item.draft.question && !item.draft.llm_failed && (
                <p className="mt-3 rounded-xl bg-blue-50 p-3 text-sm text-blue-950">
                  {item.draft.question}
                </p>
              )}
              {item.messages.length > 0 && (
                <div className="mt-3 space-y-2 rounded-xl bg-slate-50 p-3">
                  {item.messages.map((message, index) => (
                    <p
                      className="whitespace-pre-wrap text-sm text-slate-700"
                      key={`${item.draft.draft_id}-${index}`}
                    >
                      <strong>
                        {message.role === "citizen" ? "You" : "Intake"}:
                      </strong>{" "}
                      {message.text}
                    </p>
                  ))}
                </div>
              )}
              {item.draft.human_review_required && (
                <p className="mt-3 rounded-xl bg-amber-50 p-3 text-sm text-amber-950">
                  Some details could not be verified confidently. This report will
                  be sent for human review.
                </p>
              )}
              {item.draft.status === "DRAFT" && (
                <>
                  <label
                    className="sr-only"
                    htmlFor={`related-reply-${item.draft.draft_id}`}
                  >
                    Reply to this report&apos;s follow-up
                  </label>
                  <textarea
                    className="mt-3 min-h-16 w-full rounded-xl border border-slate-300 p-3 text-sm"
                    id={`related-reply-${item.draft.draft_id}`}
                    onChange={(event) =>
                      setRelatedInputs((current) => ({
                        ...current,
                        [item.draft.draft_id]: event.target.value,
                      }))
                    }
                    placeholder="Add information for this issue only"
                    value={relatedInputs[item.draft.draft_id] ?? ""}
                  />
                  <div className="mt-3 flex flex-wrap gap-2">
                    <button
                      className="rounded-xl border border-slate-300 px-4 py-2 text-sm font-semibold"
                      disabled={busy || !relatedInputs[item.draft.draft_id]?.trim()}
                      onClick={() => void replyToRelatedDraft(item)}
                      type="button"
                    >
                      Reply
                    </button>
                    <button
                      className="rounded-xl bg-emerald-800 px-4 py-2 text-sm font-semibold text-white"
                      disabled={
                        busy ||
                        item.draft.missing_details.some((detail) =>
                          detail.startsWith("policy_required:"),
                        )
                      }
                      onClick={() => void confirmRelatedDraft(item)}
                      type="button"
                    >
                      Confirm this report
                    </button>
                    <button
                      className="rounded-xl border border-red-200 px-4 py-2 text-sm font-semibold text-red-800"
                      disabled={busy}
                      onClick={() => void cancelRelatedDraft(item)}
                      type="button"
                    >
                      Cancel this report
                    </button>
                  </div>
                </>
              )}
              {item.ticket && (
                <div className="mt-3 rounded-xl bg-emerald-50 p-3 text-sm">
                  Reference number: <strong>{item.ticket.reference}</strong>
                  <p className="mt-1 break-all text-xs text-slate-700">
                    Private tracking token: {item.ticket.token}
                  </p>
                </div>
              )}
            </article>
          ))}
        </section>
      )}

      {ticket && (
        <section className="mt-5 rounded-3xl border border-emerald-200 bg-emerald-50 p-5">
          <h2 className="text-lg font-bold text-emerald-950">Report submitted</h2>
          <p className="mt-2 text-sm">
            Reference number: <strong>{ticket.reference}</strong>
          </p>
          <p className="mt-2 break-all text-xs text-slate-700">
            Private tracking token: {ticket.token}
          </p>
          <Link
            className="mt-4 inline-flex rounded-xl bg-emerald-800 px-4 py-2.5 text-sm font-semibold text-white"
            href={`/track?reference=${encodeURIComponent(ticket.reference)}`}
          >
            Track status
          </Link>
        </section>
      )}

      {error && (
        <p aria-live="polite" className="mt-4 rounded-xl bg-red-50 p-3 text-sm text-red-800">
          {error}
        </p>
      )}
      <p className="mt-5 text-center text-xs text-slate-500">
        Drafts are not submitted until you confirm. Keep your tracking token private.
      </p>
    </main>
  );
}
