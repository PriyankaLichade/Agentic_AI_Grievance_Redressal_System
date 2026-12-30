"use client";

import Link from "next/link";
import { FormEvent, useEffect, useRef, useState } from "react";

import { api, Draft } from "./lib/api";

type ChatMessage = { role: "citizen" | "assistant"; text: string };
type SavedDraft = { token: string; draft: Draft; messages: ChatMessage[] };

const STORAGE_KEY = "district-grievance-draft";

export default function HomePage() {
  const [language, setLanguage] = useState("Auto detect");
  const [text, setText] = useState("");
  const [draft, setDraft] = useState<Draft | null>(null);
  const [draftToken, setDraftToken] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [editing, setEditing] = useState(false);
  const [editText, setEditText] = useState("");
  const [busy, setBusy] = useState(false);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [audioUrl, setAudioUrl] = useState("");
  const [transcriptNote, setTranscriptNote] = useState("");
  const [voiceError, setVoiceError] = useState("");
  const [error, setError] = useState("");
  const [ticket, setTicket] = useState<{ reference: string; token: string } | null>(
    null,
  );
  const scrollRef = useRef<HTMLDivElement>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    let cancelled = false;
    const saved = sessionStorage.getItem(STORAGE_KEY);
    if (saved) {
      try {
        const value = JSON.parse(saved) as SavedDraft;
        setDraft(value.draft);
        setDraftToken(value.token);
        setMessages(value.messages);
        void api.getDraft(value.draft.draft_id, value.token)
          .then((response) => {
            if (cancelled) return;
            setDraft(response.draft);
          })
          .catch((requestError) => {
            if (!cancelled) {
              setError(
                requestError instanceof Error
                  ? requestError.message
                  : "The saved draft could not be refreshed.",
              );
            }
          });
      } catch {
        sessionStorage.removeItem(STORAGE_KEY);
        setError("The saved draft was invalid and has been cleared.");
      }
    }
    const savedTicket = sessionStorage.getItem("district-grievance-ticket");
    if (savedTicket) {
      try {
        const value = JSON.parse(savedTicket) as { reference: string; token: string };
        setTicket(value);
      } catch {
        sessionStorage.removeItem("district-grievance-ticket");
      }
    }
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, draft?.question]);

  useEffect(() => () => {
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    if (audioUrl) URL.revokeObjectURL(audioUrl);
  }, [audioUrl]);

  function saveDraft(nextDraft: Draft, token = draftToken, nextMessages = messages) {
    setDraft(nextDraft);
    setDraftToken(token);
    setMessages(nextMessages);
    sessionStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ draft: nextDraft, token, messages: nextMessages }),
    );
  }

  async function startRecording() {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setVoiceError("Audio recording is not supported in this browser. Please type your complaint.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;
      audioChunksRef.current = [];
      const options = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? { mimeType: "audio/webm;codecs=opus" }
        : undefined;
      const recorder = new MediaRecorder(stream, options);
      recorderRef.current = recorder;
      recorder.ondataavailable = (event) => {
        if (event.data.size) audioChunksRef.current.push(event.data);
      };
      recorder.onerror = () => {
        setVoiceError("Recording failed. Check microphone access and try again.");
        mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
        mediaStreamRef.current = null;
        setRecording(false);
      };
      recorder.onstop = () => {
        const blob = new Blob(audioChunksRef.current, {
          type: recorder.mimeType || "audio/webm",
        });
        setAudioBlob(blob);
        setAudioUrl(URL.createObjectURL(blob));
        mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
        mediaStreamRef.current = null;
        setRecording(false);
      };
      setVoiceError("");
      setTranscriptNote("");
      setAudioBlob(null);
      setAudioUrl("");
      recorder.start();
      setRecording(true);
    } catch (recordingError) {
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
      const denied = recordingError instanceof DOMException
        && recordingError.name === "NotAllowedError";
      setVoiceError(denied
        ? "Microphone access was denied. Allow microphone access for this site and try again."
        : "Could not start recording. Connect a microphone and check browser permissions.");
      setRecording(false);
    }
  }

  function stopRecording() {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
  }

  async function transcribeRecording() {
    if (!audioBlob || transcribing) return;
    setTranscribing(true);
    setVoiceError("");
    try {
      const result = await api.transcribeVoice(audioBlob, language);
      if (language === "Auto detect" && result.language) {
        const detected = result.language.toLowerCase();
        if (detected.startsWith("mr")) setLanguage("Marathi");
        else if (detected.startsWith("hi")) setLanguage("Hindi");
        else if (detected.startsWith("en")) setLanguage("English");
      }
      if (result.confidence !== null && result.confidence < 0.6) {
        setVoiceError("The transcription was unclear. Please re-record or type the complaint.");
      } else {
        setVoiceError("");
      }
      setText(result.transcript);
      setTranscriptNote(
        result.confidence === null
          ? "Transcription confidence is not provided by the speech service. Review and edit the transcript before sending."
          : `Detected language: ${result.language ?? "unknown"} · confidence: ${Math.round(result.confidence * 100)}%`,
      );
    } catch (requestError) {
      setVoiceError(
        requestError instanceof Error ? requestError.message : "Audio transcription could not be completed.",
      );
    } finally {
      setTranscribing(false);
    }
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = text.trim();
    if (!message || busy) return;
    setBusy(true);
    setError("");
    try {
      if (!draft) {
        const savedCitizenSession = sessionStorage.getItem("ai-redressable-citizen");
        let citizenToken: string | undefined;
        if (savedCitizenSession) {
          try {
            citizenToken = (JSON.parse(savedCitizenSession) as { access_token?: string }).access_token;
          } catch {
            sessionStorage.removeItem("ai-redressable-citizen");
          }
        }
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

  return (
    <main className="mx-auto flex min-h-screen w-full max-w-3xl flex-col px-4 py-5 sm:px-6 sm:py-10">
      <header className="mb-6 flex items-center justify-between gap-4">
        <div>
          <p className="text-sm font-semibold uppercase tracking-[0.16em] text-emerald-800">
            AI Redressable Intelligence System
          </p>
          <h1 className="mt-1 text-2xl font-bold sm:text-3xl">How can we help?</h1>
        </div>
        <Link
          className="rounded-xl px-3 py-2 text-sm font-semibold text-emerald-900 underline-offset-4 hover:underline"
          href="/account"
        >
          Citizen account
        </Link>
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
              <option>Auto detect</option>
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
                className={`rounded-xl border px-3 py-3 text-sm font-semibold ${recording ? "border-rose-700 bg-rose-50 text-rose-900" : "border-emerald-800 text-emerald-900"}`}
                disabled={busy || transcribing}
                onClick={recording ? stopRecording : startRecording}
                type="button"
              >
                {recording ? "Stop recording" : "Record voice"}
              </button>
              <button
                className="rounded-xl bg-emerald-800 px-4 py-3 text-sm font-semibold text-white hover:bg-emerald-900"
                disabled={busy || !text.trim()}
                type="submit"
              >
                {busy ? "Sending…" : "Send"}
              </button>
            </div>
            {audioUrl && (
              <div className="mt-3 flex flex-wrap items-center gap-3">
                <audio aria-label="Recorded complaint audio" controls src={audioUrl} />
                <button
                  className="rounded-lg border border-emerald-800 px-3 py-2 text-sm font-semibold text-emerald-900"
                  disabled={transcribing}
                  onClick={transcribeRecording}
                  type="button"
                >
                  {transcribing ? "Transcribing…" : "Transcribe recording"}
                </button>
              </div>
            )}
            <p className="mt-2 text-xs text-slate-500">
              Voice recordings are sent to the configured Whisper speech provider for transcription. Review the editable transcript before sending.
            </p>
            {transcriptNote && <p className="mt-2 text-sm text-slate-600">{transcriptNote}</p>}
            {voiceError && <p className="mt-2 text-sm text-rose-800" role="alert">{voiceError}</p>}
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
                <dd className="mt-1">
                  {draft.structured_data.category_name
                    ? `${draft.structured_data.category_name} (${draft.category_id})`
                    : draft.category_id ?? "No match — human review"}
                  {draft.structured_data.category_ids
                    && draft.structured_data.category_ids.length > 1
                    ? ` · Also relevant: ${draft.structured_data.category_ids.filter((id) => id !== draft.category_id).join(", ")}`
                    : ""}
                </dd>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <dt className="font-semibold text-slate-600">Location</dt>
                <dd className="mt-1">
                  {draft.location?.value ?? "Not provided"}
                  {draft.location?.status === "unverified" ? " · unverified" : ""}
                  {draft.location?.taluka ? ` · ${draft.location.taluka} taluka` : ""}
                </dd>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <dt className="font-semibold text-slate-600">Urgency</dt>
                <dd className="mt-1">{draft.urgency ?? "Not specified"}</dd>
                {draft.structured_data.urgency_reason && (
                  <dd className="mt-1 text-slate-600">{draft.structured_data.urgency_reason}</dd>
                )}
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <dt className="font-semibold text-slate-600">Incident date and time</dt>
                <dd className="mt-1">
                  {[
                    draft.structured_data.incident_datetime?.date,
                    draft.structured_data.incident_datetime?.time,
                  ].filter(Boolean).join(" ") || "Not specified"}
                  {draft.structured_data.incident_datetime?.approximate ? " (approximate)" : ""}
                </dd>
              </div>
              {draft.missing_details.length > 0 && (
                <div className="rounded-xl bg-amber-50 p-3 sm:col-span-2">
                  <dt className="font-semibold text-amber-900">Details still missing</dt>
                  <dd className="mt-1">{draft.missing_details.join(", ")}</dd>
                </div>
              )}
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
