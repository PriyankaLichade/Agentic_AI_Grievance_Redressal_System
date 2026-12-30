"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";

import { api, CitizenComplaint, CitizenSession, CitizenUser } from "../lib/api";

const SESSION_KEY = "ai-redressable-citizen";

export default function CitizenAccountPage() {
  const [session, setSession] = useState<CitizenSession | null>(null);
  const [complaints, setComplaints] = useState<CitizenComplaint[]>([]);
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploadingReference, setUploadingReference] = useState("");

  async function loadAccount(token: string, user?: CitizenUser, expiresAt = "") {
    const [currentUser, currentComplaints] = await Promise.all([
      user ? Promise.resolve(user) : api.citizenMe(token),
      api.myComplaints(token),
    ]);
    const nextSession: CitizenSession = {
      access_token: token,
      token_type: "bearer",
      expires_at: expiresAt,
      user: currentUser,
    };
    setSession(nextSession);
    setComplaints(currentComplaints);
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(nextSession));
  }

  useEffect(() => {
    const saved = sessionStorage.getItem(SESSION_KEY);
    if (!saved) return;
    try {
      const parsed = JSON.parse(saved) as CitizenSession;
      void loadAccount(parsed.access_token, parsed.user, parsed.expires_at).catch(() => {
        sessionStorage.removeItem(SESSION_KEY);
        setSession(null);
      });
    } catch {
      sessionStorage.removeItem(SESSION_KEY);
    }
  }, []);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      if (mode === "register") {
        await api.registerCitizen(email, password, displayName);
      }
      const next = await api.loginCitizen(email, password);
      setSession(next);
      sessionStorage.setItem(SESSION_KEY, JSON.stringify(next));
      await loadAccount(next.access_token, next.user, next.expires_at);
      setPassword("");
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to sign in.");
    } finally {
      setBusy(false);
    }
  }

  async function signOut() {
    if (!session) return;
    setBusy(true);
    try {
      await api.logoutCitizen(session.access_token);
    } catch {
      // Clearing the local session still gives the citizen a reliable sign-out.
    } finally {
      sessionStorage.removeItem(SESSION_KEY);
      setSession(null);
      setComplaints([]);
      setBusy(false);
    }
  }

  async function uploadEvidence(referenceNo: string, file?: File) {
    if (!session || !file) return;
    setUploadingReference(referenceNo);
    setError("");
    try {
      await api.uploadComplaintAttachment(referenceNo, session.access_token, file);
      await loadAccount(session.access_token, session.user, session.expires_at);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Upload failed.");
    } finally {
      setUploadingReference("");
    }
  }

  async function downloadEvidence(referenceNo: string, attachmentId: number, filename: string) {
    if (!session) return;
    try {
      const blob = await api.downloadCitizenAttachment(referenceNo, attachmentId, session.access_token);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      link.click();
      URL.revokeObjectURL(url);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Download failed.");
    }
  }

  return (
    <main className="mx-auto min-h-screen w-full max-w-4xl px-4 py-8 sm:px-6">
      <header className="mb-8 flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="text-sm font-semibold uppercase tracking-wide text-emerald-800">
            AI Redressable Intelligence System
          </p>
          <h1 className="mt-1 text-3xl font-bold text-slate-950">Citizen account</h1>
        </div>
        <Link className="font-semibold text-emerald-900 underline" href="/">
          Submit a complaint
        </Link>
      </header>

      {session ? (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <h2 className="text-xl font-semibold">Welcome{session.user.display_name ? `, ${session.user.display_name}` : ""}</h2>
              <p className="mt-1 text-sm text-slate-600">{session.user.email}</p>
            </div>
            <button className="rounded-lg border border-slate-300 px-4 py-2 text-sm font-semibold" disabled={busy} onClick={() => void signOut()} type="button">
              Sign out
            </button>
          </div>
          <h2 className="mt-8 text-lg font-semibold">Your complaints</h2>
          {error && <p className="mt-3 rounded-lg bg-rose-50 p-3 text-sm text-rose-800" role="alert">{error}</p>}
          {complaints.length === 0 ? (
            <p className="mt-3 rounded-xl bg-slate-50 p-4 text-sm text-slate-600">No complaints are linked to this account yet.</p>
          ) : (
            <ul className="mt-3 divide-y divide-slate-200">
              {complaints.map((complaint) => (
                <li className="py-4" key={complaint.id}>
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <p className="font-semibold">{complaint.title}</p>
                      <p className="mt-1 text-sm text-slate-600">Reference: {complaint.reference_no}</p>
                    </div>
                    <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-900">{complaint.status.replaceAll("_", " ")}</span>
                  </div>
                  <p className="mt-2 text-sm text-slate-700">{complaint.summary}</p>
                  <p className="mt-2 text-xs text-slate-500">
                    {complaint.department_name ?? "Department pending"} · {new Date(complaint.created_at).toLocaleString()}
                  </p>
                  <details className="mt-3 rounded-lg bg-slate-50 px-3 py-2">
                    <summary className="cursor-pointer text-sm font-semibold text-emerald-900">Complaint timeline</summary>
                    {complaint.timeline.length === 0 ? (
                      <p className="mt-2 text-sm text-slate-600">The complaint was received. Further updates will appear here.</p>
                    ) : (
                      <ol className="mt-3 space-y-3 border-l border-emerald-200 pl-4">
                        {complaint.timeline.map((event, index) => (
                          <li key={`${event.timestamp}-${index}`}>
                            <p className="text-sm font-medium text-slate-800">{event.action.replaceAll("_", " ").toLowerCase()}</p>
                            <time className="text-xs text-slate-500" dateTime={event.timestamp}>{new Date(event.timestamp).toLocaleString()}</time>
                          </li>
                        ))}
                      </ol>
                    )}
                  </details>
                  <section className="mt-3 rounded-lg border border-slate-200 p-3" aria-label="Complaint evidence">
                    <h3 className="text-sm font-semibold">Evidence files</h3>
                    {complaint.attachments.length > 0 && (
                      <ul className="mt-2 space-y-1 text-sm">
                        {complaint.attachments.map((attachment) => (
                          <li key={attachment.id}>
                            <button className="text-emerald-900 underline" onClick={() => void downloadEvidence(complaint.reference_no, attachment.id, attachment.filename)} type="button">
                              {attachment.filename}
                            </button>
                            <span className="ml-2 text-xs text-slate-500">{(attachment.size_bytes / 1024).toFixed(0)} KB</span>
                          </li>
                        ))}
                      </ul>
                    )}
                    <label className="mt-2 block text-xs text-slate-600">
                      Add a PDF, JPEG, or PNG (up to 8 MB)
                      <input accept="application/pdf,image/jpeg,image/png" className="mt-1 block max-w-full text-sm" disabled={uploadingReference === complaint.reference_no} onChange={(event) => { void uploadEvidence(complaint.reference_no, event.target.files?.[0]); event.currentTarget.value = ""; }} type="file" />
                    </label>
                    {uploadingReference === complaint.reference_no && <p className="mt-1 text-xs text-slate-500">Uploading evidence…</p>}
                  </section>
                </li>
              ))}
            </ul>
          )}
        </section>
      ) : (
        <section className="mx-auto max-w-lg rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7">
          <div className="mb-6 flex gap-2 rounded-xl bg-slate-100 p-1">
            <button className={`flex-1 rounded-lg px-3 py-2 text-sm font-semibold ${mode === "login" ? "bg-white shadow-sm" : "text-slate-600"}`} onClick={() => { setMode("login"); setError(""); }} type="button">Sign in</button>
            <button className={`flex-1 rounded-lg px-3 py-2 text-sm font-semibold ${mode === "register" ? "bg-white shadow-sm" : "text-slate-600"}`} onClick={() => { setMode("register"); setError(""); }} type="button">Create account</button>
          </div>
          <form className="space-y-4" onSubmit={(event) => void submit(event)}>
            {mode === "register" && (
              <label className="block text-sm font-medium">Name (optional)
                <input autoComplete="name" className="mt-1 block w-full rounded-lg border border-slate-300 px-3 py-2" maxLength={120} onChange={(event) => setDisplayName(event.target.value)} value={displayName} />
              </label>
            )}
            <label className="block text-sm font-medium">Email
              <input autoComplete="email" className="mt-1 block w-full rounded-lg border border-slate-300 px-3 py-2" onChange={(event) => setEmail(event.target.value)} required type="email" value={email} />
            </label>
            <label className="block text-sm font-medium">Password
              <input autoComplete={mode === "register" ? "new-password" : "current-password"} className="mt-1 block w-full rounded-lg border border-slate-300 px-3 py-2" minLength={mode === "register" ? 12 : 1} onChange={(event) => setPassword(event.target.value)} required type="password" value={password} />
            </label>
            {mode === "register" && <p className="text-xs text-slate-600">Use at least 12 characters.</p>}
            {error && <p className="rounded-lg bg-rose-50 p-3 text-sm text-rose-800" role="alert">{error}</p>}
            <button className="w-full rounded-lg bg-emerald-800 px-4 py-2.5 font-semibold text-white disabled:opacity-60" disabled={busy} type="submit">
              {busy ? "Please wait…" : mode === "register" ? "Create account" : "Sign in"}
            </button>
          </form>
        </section>
      )}
    </main>
  );
}
