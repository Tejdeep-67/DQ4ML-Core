import clsx from "clsx";
import { Menu, X } from "lucide-react";
import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { useEngineStatus } from "../engine";
import { Logo } from "./Logo";

const NAV = [
  { to: "/", label: "Overview", end: true },
  { to: "/datasets", label: "Datasets" },
  { to: "/experiment/new", label: "New experiment" },
  { to: "/history", label: "History" },
  { to: "/compare", label: "Compare" },
  { to: "/methodology", label: "Methodology" },
];

function EngineBadge() {
  const s = useEngineStatus();
  const color = s.phase === "ready" ? "bg-rem" : s.phase === "error" ? "bg-bad" : "bg-warn animate-pulse";
  const label = s.kind === "browser" ? (s.phase === "ready" ? "Python engine · in browser" : s.phase === "error" ? "Engine error" : "Starting engine") : "FastAPI backend";
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-surface px-2.5 py-1 text-[11px] font-medium text-ink-2" title={s.message}>
      <span className={clsx("h-1.5 w-1.5 rounded-full", color)} />
      {label}
    </span>
  );
}

function EngineBanner() {
  const s = useEngineStatus();
  if (s.kind !== "browser" || s.phase === "ready") return null;
  if (s.phase === "error") {
    return (
      <div className="border-b border-red-200 bg-red-50 px-4 py-2.5 text-center text-[13px] text-bad">
        {s.message} <button className="ml-2 underline" onClick={() => location.reload()}>Reload</button>
      </div>
    );
  }
  return (
    <div className="border-b border-line bg-surface/90 px-4 py-2" role="status" aria-live="polite">
      <div className="mx-auto flex max-w-6xl items-center gap-3 text-[12.5px] text-ink-2">
        <span className="shrink-0 font-medium">Preparing the Python engine</span>
        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-line-2">
          <div className="h-full rounded-full bg-navy transition-[width] duration-500" style={{ width: `${Math.max(4, s.progress * 100)}%` }} />
        </div>
        <span className="hidden truncate text-muted sm:inline">{s.message}</span>
      </div>
    </div>
  );
}

export default function Layout() {
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  useEffect(() => {
    setOpen(false);
    window.scrollTo(0, 0);
  }, [loc.pathname]);

  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-40 border-b border-line bg-paper/90 backdrop-blur supports-[backdrop-filter]:bg-paper/75">
        <div className="mx-auto flex h-14 max-w-6xl items-center gap-4 px-4 sm:px-6">
          <NavLink to="/" className="flex shrink-0 items-center gap-2.5" aria-label="DQ4ML-Core home">
            <Logo className="h-7 w-7" />
            <span className="font-serif text-[17px] font-semibold tracking-tight text-ink">DQ4ML<span className="text-muted">-Core</span></span>
          </NavLink>
          <nav className="ml-4 hidden items-center gap-0.5 lg:flex" aria-label="Main">
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to} end={n.end}
                className={({ isActive }) => clsx("rounded-md px-3 py-1.5 text-[13.5px] font-medium transition-colors", isActive ? "bg-surface text-ink shadow-[0_0_0_1px_var(--color-line)]" : "text-ink-2 hover:text-ink")}>
                {n.label}
              </NavLink>
            ))}
            <a href="/dashboard/" className="rounded-md px-3 py-1.5 text-[13.5px] font-medium text-ink-2 transition-colors hover:text-ink">Quality dashboard</a>
          </nav>
          <div className="ml-auto flex items-center gap-2">
            <span className="hidden sm:inline-flex"><EngineBadge /></span>
            <button className="btn-ghost -mr-2 px-2 lg:hidden" aria-label={open ? "Close menu" : "Open menu"} aria-expanded={open} onClick={() => setOpen((o) => !o)}>
              {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>
        {open && (
          <nav className="border-t border-line bg-paper px-4 pb-4 pt-2 lg:hidden" aria-label="Mobile">
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to} end={n.end}
                className={({ isActive }) => clsx("block rounded-lg px-3 py-2.5 text-[15px] font-medium", isActive ? "bg-surface text-ink" : "text-ink-2")}>
                {n.label}
              </NavLink>
            ))}
            <a href="/dashboard/" className="block rounded-lg px-3 py-2.5 text-[15px] font-medium text-ink-2">Quality dashboard</a>
            <div className="mt-3 px-3"><EngineBadge /></div>
          </nav>
        )}
        <EngineBanner />
      </header>
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-7 sm:px-6 sm:py-10">
        <Outlet />
      </main>
      <footer className="border-t border-line">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-6 text-[12.5px] text-muted sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <span>DQ4ML-Core · controlled data quality experiments for tabular machine learning</span>
          <span>Major project · B.Tech CSE (Data Science), RVR &amp; JC College of Engineering</span>
        </div>
      </footer>
    </div>
  );
}
