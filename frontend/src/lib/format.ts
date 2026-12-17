import type { Condition, Issue, Meta, TaskType } from "../engine";

export const CONDITION_LABEL: Record<Condition, string> = { baseline: "Baseline", corrupted: "Corrupted", remediated: "Remediated" };
export const CONDITION_COLOR: Record<Condition, string> = { baseline: "#3d5a8a", corrupted: "#b8512e", remediated: "#1e7a69" };
export const CONDITION_SOFT: Record<Condition, string> = { baseline: "#e7edf6", corrupted: "#f8e9e2", remediated: "#e1f2ee" };
export const CONDITION_HINT: Record<Condition, string> = {
  baseline: "Clean training data",
  corrupted: "Training data with the injected issue",
  remediated: "Corrupted training data after remediation",
};

export const ISSUE_LABEL: Record<Issue, string> = { missing: "Missing Values", outliers: "Outliers", duplicates: "Duplicate Records", mislabeled: "Mislabeled Data", imbalance: "Class Imbalance" };
export const ISSUE_SHORT: Record<Issue, string> = { missing: "Missing", outliers: "Outliers", duplicates: "Duplicates", mislabeled: "Mislabeled", imbalance: "Imbalance" };
export const TASK_LABEL: Record<TaskType, string> = { classification: "Classification", regression: "Regression" };

export function fmt(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e6 || a < 1e-4)) return v.toExponential(2);
  if (a >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 1 });
  return v.toFixed(digits);
}

export function fmtInt(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  return Math.round(v).toLocaleString();
}

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v.toFixed(digits)}%`;
}

export function fmtSigned(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const s = fmt(Math.abs(v), digits);
  return v > 0 ? `+${s}` : v < 0 ? `−${s}` : s;
}

export function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined) return "—";
  if (p < 0.0001) return "< 0.0001";
  return p.toFixed(4);
}

export function fmtBytes(b: number): string {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / 1024 / 1024).toFixed(1)} MB`;
}

export function fmtDuration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.floor(ms / 60000)} min ${Math.round((ms % 60000) / 1000)} s`;
}

export function fmtDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : iso + "Z");
  return d.toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function modelLabel(meta: Meta | null | undefined, key: string): string {
  return meta?.models[key]?.label ?? key.replace(/_/g, " ");
}

export function remediationLabel(meta: Meta | null | undefined, issue: Issue, key: string): string {
  return meta?.remediation[issue]?.[key]?.label ?? key.replace(/_/g, " ");
}

export function metricLabel(meta: Meta | null | undefined, task: TaskType, key: string): string {
  return meta?.metrics[task]?.[key]?.label ?? key.toUpperCase();
}

export function severityText(issue: Issue, severity: string, value: number | null | undefined): string {
  if (severity === "none") return "No injection";
  if (value === null || value === undefined) return severity;
  const v = issue === "imbalance" ? `${value}:1 ratio` : `${+(value * 100).toFixed(1)}%`;
  return severity === "custom" ? v : `${severity[0].toUpperCase()}${severity.slice(1)} · ${v}`;
}

export const RECOVERY_TEXT: Record<string, { label: string; tone: "ok" | "warn" | "bad" | "neutral" }> = {
  full: { label: "Fully recovered", tone: "ok" },
  exceeded_baseline: { label: "Exceeded baseline", tone: "ok" },
  partial: { label: "Partially recovered", tone: "warn" },
  none: { label: "No recovery", tone: "bad" },
  harmful: { label: "Remediation made it worse", tone: "bad" },
  no_degradation: { label: "Corruption caused no loss", tone: "neutral" },
  below_noise: { label: "Loss below measurable change", tone: "neutral" },
  undefined: { label: "Not defined", tone: "neutral" },
};

export function recoveryText(status: string | null | undefined) {
  return RECOVERY_TEXT[status ?? "undefined"] ?? { label: status ?? "—", tone: "neutral" as const };
}
