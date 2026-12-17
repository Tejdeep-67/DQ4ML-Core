import clsx from "clsx";
import { Menu, X } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { useEngineStatus } from "../engine";
import { Logo } from "./Logo";

const NAV = [
  { to: "/", label: "Controlled Experiments", end: true },
  { to: "/quality", label: "Quality Checks" },
  { to: "/history", label: "History" },
  { to: "/methodology", label: "Paper & Guide" },
];

function EngineBadge() {
  const s = useEngineStatus();
  const color = s.phase === "ready" ? "bg-emerald-500" : s.phase === "error" ? "bg-red-500" : "bg-amber-500 animate-pulse";
  const label =
    s.kind === "browser"
      ? s.phase === "ready"
        ? "In-browser Python · Pyodide"
        : s.phase === "error"
          ? "Engine error"
          : "Starting Python engine…"
      : "FastAPI + SQLite backend";
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full border border-line bg-surface px-2.5 py-1 text-[11px] font-medium text-ink-2"
      title={s.message}
    >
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
        {s.message}{" "}
        <button className="ml-2 underline cursor-pointer" onClick={() => location.reload()}>
          Reload
        </button>
      </div>
    );
  }
  return (
    <div className="border-b border-line bg-surface/90 px-4 py-2" role="status" aria-live="polite">
      <div className="mx-auto flex max-w-6xl items-center gap-3 text-[12.5px] text-ink-2">
        <span className="shrink-0 font-medium">Loading Python scientific engine (scikit-learn + XGBoost)</span>
        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-line-2">
          <div className="h-full rounded-full bg-sky-600 transition-[width] duration-500" style={{ width: `${Math.max(4, s.progress * 100)}%` }} />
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
      <header className="sticky top-0 z-40 border-b border-line bg-surface/95 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <Link to="/" className="flex items-center gap-2.5 shrink-0">
            <Logo className="h-8 w-8 shrink-0" />
            <div className="leading-tight">
              <div className="text-sm font-bold tracking-tight text-navy">DQ4ML-Core</div>
              <div className="text-[10.5px] text-muted hidden sm:block">Data Quality Remediation Studio</div>
            </div>
          </Link>

          <nav className="hidden md:flex items-center gap-1" aria-label="Main navigation">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) =>
                  clsx(
                    "rounded-xl px-3.5 py-2 text-sm font-medium transition-colors",
                    isActive ? "bg-sky-50 text-sky-900 font-semibold" : "text-ink-2 hover:bg-line-2 hover:text-ink",
                  )
                }
              >
                {n.label}
              </NavLink>
            ))}
          </nav>

          <div className="flex items-center gap-2">
            <EngineBadge />
            <button
              type="button"
              className="md:hidden rounded-lg p-2 text-ink-2 hover:bg-line-2"
              aria-label="Toggle menu"
              onClick={() => setOpen((v) => !v)}
            >
              {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {open && (
          <nav className="border-t border-line bg-surface px-4 py-3 md:hidden space-y-1">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) =>
                  clsx(
                    "block rounded-xl px-3.5 py-2.5 text-sm font-medium",
                    isActive ? "bg-sky-50 text-sky-900 font-semibold" : "text-ink-2 hover:bg-line-2",
                  )
                }
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
        )}
      </header>

      <EngineBanner />

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 sm:py-8">
        <Outlet />
      </main>

      <footer className="border-t border-line bg-surface/70 py-5 text-xs text-muted">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2 px-4 sm:px-6">
          <div>
            <strong>DQ4ML-Core</strong> · Evaluating Data Quality Remediation for Machine Learning on Tabular Data · RVR &amp; JC College of Engineering
          </div>
          <div className="flex items-center gap-4">
            <Link to="/experiment/new" className="hover:text-ink underline-offset-2 hover:underline">
              Single-Model + SHAP Workbench
            </Link>
            <Link to="/datasets" className="hover:text-ink underline-offset-2 hover:underline">
              Manage Datasets
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
