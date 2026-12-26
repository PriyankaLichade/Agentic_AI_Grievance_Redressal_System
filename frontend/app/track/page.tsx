"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";

import { api, TicketStatus } from "../lib/api";

export default function TrackPage() {
  const [reference, setReference] = useState("");
  const [token, setToken] = useState("");
  const [ticket, setTicket] = useState<TicketStatus | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const queryReference = new URLSearchParams(window.location.search).get("reference");
    const saved = sessionStorage.getItem("district-grievance-ticket");
    if (queryReference) setReference(queryReference);
    if (saved) {
      const value = JSON.parse(saved) as { reference: string; token: string };
      if (!queryReference) setReference(value.reference);
      setToken(value.token);
    }
  }, []);

  async function findTicket(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setTicket(null);
    try {
      const result = await api.track(reference.trim(), token.trim());
      setTicket(result);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to find this report.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function respondToResolution(decision: "confirm" | "dispute") {
    if (!ticket || busy) return;
    setBusy(true);
    setError("");
    try {
      if (decision === "confirm") {
        await api.confirmResolution(ticket.reference_no, token.trim());
      } else {
        await api.disputeResolution(ticket.reference_no, token.trim());
      }
      setTicket(await api.track(ticket.reference_no, token.trim()));
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to record your response.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto min-h-screen w-full max-w-2xl px-4 py-8 sm:px-6 sm:py-14">
      <Link className="text-sm font-semibold text-emerald-800 underline" href="/">
        ← Back to chat
      </Link>
      <section className="mt-5 rounded-3xl border border-slate-200 bg-white p-5 shadow-sm sm:p-8">
        <p className="text-sm font-semibold uppercase tracking-wide text-emerald-800">
          Private status lookup
        </p>
        <h1 className="mt-2 text-2xl font-bold">Track your report</h1>
        <p className="mt-2 text-sm leading-6 text-slate-600">
          Enter both the reference number and the private token shown after submission.
        </p>
        <form className="mt-6 space-y-4" onSubmit={findTicket}>
          <label className="block text-sm font-semibold" htmlFor="reference">
            Reference number
            <input
              autoComplete="off"
              className="mt-1.5 w-full rounded-xl border border-slate-300 px-3 py-3 font-normal"
              id="reference"
              onChange={(event) => setReference(event.target.value)}
              required
              value={reference}
            />
          </label>
          <label className="block text-sm font-semibold" htmlFor="token">
            Private tracking token
            <input
              autoComplete="off"
              className="mt-1.5 w-full rounded-xl border border-slate-300 px-3 py-3 font-normal"
              id="token"
              onChange={(event) => setToken(event.target.value)}
              required
              type="password"
              value={token}
            />
          </label>
          <button
            className="w-full rounded-xl bg-emerald-800 px-4 py-3 font-semibold text-white hover:bg-emerald-900 sm:w-auto"
            disabled={busy || !reference.trim() || !token.trim()}
            type="submit"
          >
            {busy ? "Checking…" : "Check status"}
          </button>
        </form>

        {error && (
          <p aria-live="polite" className="mt-4 rounded-xl bg-red-50 p-3 text-sm text-red-800">
            {error}
          </p>
        )}

        {ticket && (
          <div className="mt-6 space-y-4">
            <dl className="grid gap-3 rounded-2xl bg-emerald-50 p-4 text-sm sm:grid-cols-2">
              <div>
                <dt className="font-semibold text-slate-600">Reference</dt>
                <dd className="mt-1 break-all">{ticket.reference_no}</dd>
              </div>
              <div>
                <dt className="font-semibold text-slate-600">Status</dt>
                <dd className="mt-1">{ticket.status.replaceAll("_", " ")}</dd>
              </div>
              <div>
                <dt className="font-semibold text-slate-600">Review route</dt>
                <dd className="mt-1">{ticket.decision.replaceAll("_", " ")}</dd>
              </div>
              <div>
                <dt className="font-semibold text-slate-600">Location check</dt>
                <dd className="mt-1">
                  {ticket.location_verified ? "Verified" : "Unverified"}
                </dd>
              </div>
            </dl>
            {ticket.proposal_text && (
              <section className="rounded-2xl border border-emerald-200 p-4">
                <h2 className="font-semibold">Proposed resolution</h2>
                <p className="mt-2 whitespace-pre-wrap text-sm leading-6 text-slate-700">
                  {ticket.proposal_text}
                </p>
                {ticket.citizen_decision === "AWAITING" &&
                  ticket.status === "RESOLUTION_PROPOSED" && (
                    <div className="mt-4 flex flex-wrap gap-3">
                      <button
                        className="rounded-xl bg-emerald-800 px-4 py-2 text-sm font-semibold text-white disabled:opacity-50"
                        disabled={busy}
                        onClick={() => respondToResolution("confirm")}
                        type="button"
                      >
                        Confirm resolution
                      </button>
                      <button
                        className="rounded-xl border border-rose-700 px-4 py-2 text-sm font-semibold text-rose-800 disabled:opacity-50"
                        disabled={busy}
                        onClick={() => respondToResolution("dispute")}
                        type="button"
                      >
                        Dispute and reopen
                      </button>
                    </div>
                  )}
                {ticket.citizen_decision === "CONFIRMED" && (
                  <p className="mt-3 text-sm text-emerald-900">
                    You confirmed this resolution. An officer will close the case.
                  </p>
                )}
                {ticket.citizen_decision === "DISPUTED" && (
                  <p className="mt-3 text-sm text-rose-800">
                    You disputed this resolution; the case has been reopened.
                  </p>
                )}
              </section>
            )}
          </div>
        )}
      </section>
    </main>
  );
}
