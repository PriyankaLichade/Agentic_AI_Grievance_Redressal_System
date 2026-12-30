"use client";

import Link from "next/link";
import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";

import { api } from "../../lib/api";

const SESSION_KEY = "district-grievance-officer";

export default function OfficerLoginPage() {
  const router = useRouter();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function signIn(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const session = await api.officerLogin(username, password);
      sessionStorage.setItem(SESSION_KEY, JSON.stringify(session));
      setPassword("");
      router.replace("/officer");
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to sign in.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto min-h-screen max-w-xl px-4 py-10 sm:px-6">
      <Link className="text-sm font-semibold text-emerald-800 underline" href="/">
        ← Citizen sign in
      </Link>
      <section className="mt-5 rounded-3xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
        <p className="text-sm font-semibold uppercase tracking-wide text-emerald-800">
          Officer workspace
        </p>
        <h1 className="mt-2 text-2xl font-bold">Officer Login</h1>
        <p className="mt-2 text-sm leading-6 text-slate-600">
          Officer accounts are provisioned by an administrator. Sign-up is not available here.
        </p>
        <form className="mt-6 space-y-4" onSubmit={(event) => void signIn(event)}>
          <label className="block text-sm font-semibold" htmlFor="officer-username">
            Username
            <input
              autoComplete="username"
              className="mt-1.5 w-full rounded-xl border border-slate-300 px-3 py-3 font-normal"
              id="officer-username"
              maxLength={80}
              onChange={(event) => setUsername(event.target.value)}
              required
              value={username}
            />
          </label>
          <label className="block text-sm font-semibold" htmlFor="officer-password">
            Password
            <input
              autoComplete="current-password"
              className="mt-1.5 w-full rounded-xl border border-slate-300 px-3 py-3 font-normal"
              id="officer-password"
              maxLength={200}
              onChange={(event) => setPassword(event.target.value)}
              required
              type="password"
              value={password}
            />
          </label>
          {error && (
            <p aria-live="polite" className="rounded-xl bg-red-50 p-3 text-sm text-red-800">
              {error}
            </p>
          )}
          <button
            className="w-full rounded-xl bg-emerald-800 px-4 py-3 font-semibold text-white disabled:opacity-50 sm:w-auto"
            disabled={busy}
            type="submit"
          >
            {busy ? "Signing in…" : "Sign In"}
          </button>
        </form>
      </section>
    </main>
  );
}
