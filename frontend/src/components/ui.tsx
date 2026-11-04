import clsx from "clsx";
import { AlertTriangle, Info, Loader2 } from "lucide-react";
import { useState, type ReactNode } from "react";
import { CONDITION_COLOR, CONDITION_LABEL, recoveryText } from "../lib/format";
import type { Condition } from "../engine";

export function PageHeader({ eyebrow, title, children, actions }: { eyebrow?: ReactNode; title: ReactNode; children?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-col gap-4 sm:mb-8 md:flex-row md:items-end md:justify-between">
      <div className="min-w-0">
        {eyebrow && <div className="eyebrow mb-2">{eyebrow}</div>}
        <h1 className="text-[1.65rem] leading-tight font-semibold sm:text-3xl">{title}</h1>
        {children && <div className="mt-2 max-w-3xl text-[15px] leading-relaxed text-ink-2">{children}</div>}
      </div>
      {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
    </header>
  );
}

export function Card({ title, subtitle, actions, children, className, pad = true }: { title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; pad?: boolean }) {
  return (
    <section className={clsx("card min-w-0", className)}>
      {(title || actions) && (
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line-2 px-5 py-4 sm:px-6">
          <div className="min-w-0">
            {title && <h2 className="font-sans text-[15px] font-semibold text-ink">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-[13px] text-muted">{subtitle}</p>}
          </div>
          {actions}
        </div>
      )}
      <div className={pad ? "card-pad" : ""}>{children}</div>
    </section>
  );
}

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={clsx("h-4 w-4 animate-spin", className)} aria-hidden />;
}

export function Loading({ text = "Loading" }: { text?: string }) {
  return (
    <div className="flex items-center gap-2 py-10 text-sm text-muted" role="status">
      <Spinner /> {text}
    </div>
  );
}

export function ErrorBox({ error, title = "Something went wrong", action }: { error: Error | string | null; title?: string; action?: ReactNode }) {
  if (!error) return null;
  const msg = typeof error === "string" ? error : error.message;
  const details = typeof error === "object" ? (error as Error & { details?: unknown }).details : undefined;
  return (
    <div className="rounded-xl border border-red-200 bg-red-50/70 p-4 text-sm text-bad" role="alert">
      <div className="flex items-start gap-2">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
        <div className="min-w-0">
          <div className="font-semibold">{title}</div>
          <div className="mt-0.5 text-[13px] leading-relaxed text-red-900/80">{msg}</div>
          {Array.isArray(details) && details.length > 0 && (
            <ul className="mt-2 list-disc pl-4 text-[12px] text-red-900/70">
              {details.slice(0, 6).map((d, i) => <li key={i}>{typeof d === "string" ? d : JSON.stringify(d)}</li>)}
            </ul>
          )}
          {action && <div className="mt-3">{action}</div>}
        </div>
      </div>
    </div>
  );
}

export function Notice({ children, tone = "info", className }: { children: ReactNode; tone?: "info" | "warn" | "ok"; className?: string }) {
  const styles = {
    info: "border-blue-200/70 bg-base-soft/60 text-ink-2",
    warn: "border-amber-200 bg-amber-50 text-amber-950/80",
    ok: "border-emerald-200 bg-rem-soft/70 text-emerald-950/80",
  }[tone];
  const Icon = tone === "warn" ? AlertTriangle : Info;
  return (
    <div className={clsx("flex gap-2 rounded-lg border px-3 py-2.5 text-[13px] leading-relaxed", styles, className)}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0 opacity-70" />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

export function Empty({ icon, title, children, action }: { icon?: ReactNode; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center px-4 py-12 text-center">
      {icon && <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-full bg-line-2 text-muted">{icon}</div>}
      <div className="font-serif text-lg font-semibold text-ink">{title}</div>
      {children && <p className="mt-1 max-w-md text-sm text-muted">{children}</p>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function Tip({ text, className }: { text: string; className?: string }) {
  const [open, setOpen] = useState(false);
  return (
    <span className={clsx("relative inline-flex align-middle", className)}>
      <button type="button" aria-label="More information" className="text-muted hover:text-ink" onClick={() => setOpen((o) => !o)} onBlur={() => setOpen(false)} onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
        <Info className="h-3.5 w-3.5" />
      </button>
      {open && (
        <span role="tooltip" className="absolute bottom-full left-1/2 z-30 mb-2 w-64 -translate-x-1/2 rounded-lg bg-ink px-3 py-2 text-left text-[12px] leading-snug font-normal normal-case tracking-normal text-white shadow-lg">
          {text}
        </span>
      )}
    </span>
  );
}

export function ConditionDot({ c, className }: { c: Condition; className?: string }) {
  return <span className={clsx("inline-block h-2.5 w-2.5 shrink-0 rounded-full", className)} style={{ background: CONDITION_COLOR[c] }} />;
}

export function ConditionLegend({ conditions = ["baseline", "corrupted", "remediated"] as Condition[] }) {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 text-[12px] text-ink-2">
      {conditions.map((c) => (
        <span key={c} className="inline-flex items-center gap-1.5"><ConditionDot c={c} />{CONDITION_LABEL[c]}</span>
      ))}
    </div>
  );
}

export function RecoveryBadge({ status, className }: { status: string | null | undefined; className?: string }) {
  const r = recoveryText(status);
  const tone = {
    ok: "bg-rem-soft text-rem border-emerald-200",
    warn: "bg-amber-50 text-warn border-amber-200",
    bad: "bg-red-50 text-bad border-red-200",
    neutral: "bg-line-2 text-ink-2 border-line",
  }[r.tone];
  return <span className={clsx("inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium whitespace-nowrap", tone, className)}>{r.label}</span>;
}

export function StatusBadge({ status }: { status: string }) {
  const tone = status === "completed" ? "bg-rem-soft text-rem border-emerald-200" : status === "failed" ? "bg-red-50 text-bad border-red-200" : "bg-amber-50 text-warn border-amber-200";
  return <span className={clsx("inline-flex rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize", tone)}>{status}</span>;
}

export function KV({ items, cols = 2 }: { items: [ReactNode, ReactNode][]; cols?: 1 | 2 | 3 }) {
  return (
    <dl className={clsx("grid gap-x-6 gap-y-3 text-sm", cols === 1 ? "grid-cols-1" : cols === 2 ? "grid-cols-1 sm:grid-cols-2" : "grid-cols-1 sm:grid-cols-2 lg:grid-cols-3")}>
      {items.map(([k, v], i) => (
        <div key={i} className="min-w-0">
          <dt className="text-[12px] text-muted">{k}</dt>
          <dd className="mt-0.5 break-words text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Tabs<T extends string>({ value, onChange, options }: { value: T; onChange: (v: T) => void; options: { value: T; label: ReactNode }[] }) {
  return (
    <div className="inline-flex max-w-full overflow-x-auto rounded-lg border border-line bg-line-2 p-0.5" role="tablist">
      {options.map((o) => (
        <button key={o.value} role="tab" aria-selected={value === o.value} onClick={() => onChange(o.value)}
          className={clsx("rounded-md px-3 py-1.5 text-[13px] font-medium whitespace-nowrap transition-colors", value === o.value ? "bg-surface text-ink shadow-sm" : "text-muted hover:text-ink")}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Segmented<T extends string>({ value, onChange, options, name }: { value: T; onChange: (v: T) => void; options: { value: T; label: ReactNode; hint?: ReactNode; disabled?: boolean }[]; name: string }) {
  return (
    <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(auto-fit, minmax(${options.length > 3 ? 130 : 150}px, 1fr))` }} role="radiogroup" aria-label={name}>
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={value === o.value} disabled={o.disabled} onClick={() => onChange(o.value)}
          className={clsx("rounded-lg border px-3 py-2.5 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-45",
            value === o.value ? "border-navy bg-base-soft/70 ring-1 ring-navy" : "border-line bg-surface hover:border-ink-2/30")}>
          <div className="text-[13px] font-semibold text-ink">{o.label}</div>
          {o.hint && <div className="mt-0.5 text-[12px] leading-snug text-muted">{o.hint}</div>}
        </button>
      ))}
    </div>
  );
}
