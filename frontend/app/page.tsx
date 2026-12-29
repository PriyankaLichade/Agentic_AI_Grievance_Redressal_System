"use client";

import Link from "next/link";
import { FormEvent, useEffect, useRef, useState } from "react";

import { api, Draft } from "./lib/api";

type ChatMessage = { role: "citizen" | "assistant"; text: string };
type SavedDraft = { token: string; draft: Draft; messages: ChatMessage[] };

const STORAGE_KEY = "district-grievance-draft";
const CITIZEN_SESSION_KEY = "district-grievance-citizen";

export default function HomePage() {
  const [language, setLanguage] = useState("English");
  const [text, setText] = useState("");
  const [draft, setDraft] = useState<Draft | null>(null);
  const [draftToken, setDraftToken] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [editing, setEditing] = useState(false);
  const [editText, setEditText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [ticket, setTicket] = useState<{ reference: string; token: string } | null>(
    null,
  );
  const [citizenToken, setCitizenToken] = useState("");
  const [citizenIdentifier, setCitizenIdentifier] = useState("");
  const [otpCode, setOtpCode] = useState("");
  const [otpChallenge, setOtpChallenge] = useState("");
  const [developmentCode, setDevelopmentCode] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setCitizenToken(sessionStorage.getItem(CITIZEN_SESSION_KEY) ?? "");
    const saved = sessionStorage.getItem(STORAGE_KEY);
    if (saved) {
      const value = JSON.parse(saved) as SavedDraft;
      setDraft(value.draft);
      setDraftToken(value.token);
      setMessages(value.messages);
    }
    const savedTicket = sessionStorage.getItem("district-grievance-ticket");
    if (savedTicket) {
      const value = JSON.parse(savedTicket) as { reference: string; token: string };
      setTicket(value);
    }
  }, []);

  async function requestCitizenCode(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const result = await api.requestCitizenOtp(citizenIdentifier, "login");
      setOtpChallenge(result.challenge_id);
      setDevelopmentCode(result.development_code ?? "");
      setOtpCode(result.development_code ?? "");
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Please try again.");
    } finally {
      setBusy(false);
    }
  }

  async function verifyCitizenCode(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!otpChallenge) return;
    setBusy(true);
    setError("");
    try {
      const result = await api.verifyCitizenOtp(
        citizenIdentifier,
        otpChallenge,
        otpCode,
        "login",
      );
      sessionStorage.setItem(CITIZEN_SESSION_KEY, result.access_token);
      setCitizenToken(result.access_token);
      setOtpChallenge("");
      setDevelopmentCode("");
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Please try again.");
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    scrollRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, draft?.question]);

  function saveDraft(nextDraft: Draft, token = draftToken, nextMessages = messages) {
    setDraft(nextDraft);
    setDraftToken(token);
    setMessages(nextMessages);
    sessionStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ draft: nextDraft, token, messages: nextMessages }),
    );
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = text.trim();
    if (!message || busy) return;
    setBusy(true);
    setError("");
    try {
      if (!draft) {
        const result = await api.startDraft(message, language, citizenToken);
        const nextMessages: ChatMessage[] = [{ role: "citizen", text: message }];
        if (result.draft.question) {
          nextMessages.push({ role: "assistant", text: result.draft.question });
        }
        saveDraft(result.draft, result.access_token, nextMessages);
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
      sessionStorage.setItem(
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
      sessionStorage.removeItem(STORAGE_KEY);
      setDraft(null);
      setDraftToken("");
      setMessages([]);
      setTicket(null);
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
    if (draft?.status === "DRAFT") {
      if (!window.confirm("Discard this draft and start a new complaint?")) return;
      setBusy(true);
      setError("");
      try {
        await api.cancel(draft.draft_id, draftToken);
      } catch (requestError) {
        setError(
          requestError instanceof Error ? requestError.message : "Please try again.",
        );
        return;
      } finally {
        setBusy(false);
      }
    }
    sessionStorage.removeItem(STORAGE_KEY);
    setDraft(null);
    setDraftToken("");
    setMessages([]);
    setText("");
    setError("");
    setTicket(null);
    setEditing(false);
  }

  const canSend = !draft || (draft.status === "DRAFT" && !draft.llm_failed);
  const visibleMessages =
    draft?.llm_failed
      ? messages.filter((message) => message.role !== "assistant")
      : messages;

  if (!citizenToken) {
    return (
      <main className="mx-auto min-h-screen w-full max-w-2xl px-4 py-8 sm:px-6 sm:py-14">
        <section className="rounded-3xl border border-slate-200 bg-white p-5 shadow-sm sm:p-8">
          <p className="text-sm font-semibold uppercase tracking-wide text-emerald-800">
            District grievance support
          </p>
          <h1 className="mt-2 text-2xl font-bold">Verify your contact to continue</h1>
          <p className="mt-2 text-sm leading-6 text-slate-600">
            We use a one-time code to protect access to your grievance. Your
            contact detail is not shown in the grievance dashboard.
          </p>
          {!otpChallenge ? (
            <form className="mt-6 space-y-4" onSubmit={requestCitizenCode}>
              <label className="block text-sm font-semibold" htmlFor="citizen-identifier">
                Email or phone number
                <input
                  autoComplete="email"
                  className="mt-1.5 w-full rounded-xl border border-slate-300 px-3 py-3 font-normal"
                  id="citizen-identifier"
                  maxLength={254}
                  onChange={(event) => setCitizenIdentifier(event.target.value)}
                  required
                  value={citizenIdentifier}
                />
              </label>
              <button
                className="rounded-xl bg-emerald-800 px-4 py-3 font-semibold text-white disabled:opacity-50"
                disabled={busy}
                type="submit"
              >
                {busy ? "Sending…" : "Send one-time code"}
              </button>
            </form>
          ) : (
            <form className="mt-6 space-y-4" onSubmit={verifyCitizenCode}>
              <label className="block text-sm font-semibold" htmlFor="citizen-otp">
                One-time code
                <input
                  autoComplete="one-time-code"
                  className="mt-1.5 w-full rounded-xl border border-slate-300 px-3 py-3 font-normal"
                  id="citizen-otp"
                  inputMode="numeric"
                  maxLength={6}
                  onChange={(event) => setOtpCode(event.target.value)}
                  required
                  value={otpCode}
                />
              </label>
              {developmentCode && (
                <p className="rounded-xl bg-amber-50 p-3 text-sm text-amber-900">
                  Development-only OTP: <strong>{developmentCode}</strong>
                </p>
              )}
              <button
                className="rounded-xl bg-emerald-800 px-4 py-3 font-semibold text-white disabled:opacity-50"
                disabled={busy || otpCode.length !== 6}
                type="submit"
              >
                {busy ? "Verifying…" : "Verify and continue"}
              </button>
            </form>
          )}
          {error && (
            <p aria-live="polite" className="mt-4 rounded-xl bg-red-50 p-3 text-sm text-red-800">
              {error}
            </p>
          )}
          <Link className="mt-6 inline-block text-sm font-semibold text-emerald-800 underline" href="/track">
            Recover access to an existing grievance
          </Link>
        </section>
      </main>
    );
  }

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
                disabled={busy}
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
