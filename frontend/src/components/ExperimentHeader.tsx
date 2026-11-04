import clsx from "clsx";
import { Download, Trash2 } from "lucide-react";
import { useState } from "react";
import { NavLink, useNavigate } from "react-router-dom";
import { engine, type Experiment } from "../engine";
import { fmtDate, fmtDuration, ISSUE_LABEL, modelLabel, remediationLabel, severityText, TASK_LABEL } from "../lib/format";
import { useMeta } from "../lib/meta";
import { PageHeader, StatusBadge } from "./ui";

export function ExperimentHeader({ e }: { e: Experiment }) {
  const { meta } = useMeta();
  const nav = useNavigate();
  const [busy, setBusy] = useState(false);

  const download = () => {
    const blob = new Blob([JSON.stringify(e, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `dq4ml-experiment-${e.id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const remove = async () => {
    if (!confirm("Delete this experiment from the history? This cannot be undone.")) return;
    setBusy(true);
    try { await engine.deleteExperiment(e.id); nav("/history"); } finally { setBusy(false); }
  };

  const tab = (to: string, label: string, end = false) => (
    <NavLink to={to} end={end} className={({ isActive }) => clsx("border-b-2 px-1 pb-2.5 text-[14px] font-medium", isActive ? "border-navy text-ink" : "border-transparent text-muted hover:text-ink")}>{label}</NavLink>
  );

  return (
    <div className="mb-6">
      <PageHeader eyebrow={<span className="inline-flex items-center gap-2">Experiment <span className="font-mono normal-case tracking-normal">{e.id.slice(0, 8)}</span> <StatusBadge status={e.status} /></span>}
        title={e.label || e.dataset_name}
        actions={<>
          <button className="btn-secondary" onClick={download}><Download className="h-4 w-4" /> JSON</button>
          <button className="btn-danger" onClick={remove} disabled={busy}><Trash2 className="h-4 w-4" /> Delete</button>
        </>}>
        {e.label && <>{e.dataset_name} · </>}{ISSUE_LABEL[e.issue]} ({severityText(e.issue, e.severity, e.severity_value)}) → {remediationLabel(meta, e.issue, e.remediation)} → {modelLabel(meta, e.model)}
        <span className="block text-[13px] text-muted">{TASK_LABEL[e.task_type]} · target <span className="font-mono">{e.target}</span> · {e.repeats} run{e.repeats > 1 ? "s" : ""} · seed {e.seed} · {fmtDate(e.created_at)} · {fmtDuration(e.duration_ms)} · {e.engine === "browser" ? "in-browser engine" : "server engine"}</span>
      </PageHeader>
      <nav className="-mt-2 flex gap-6 border-b border-line">
        {tab(`/experiments/${e.id}`, "Results", true)}
        {tab(`/experiments/${e.id}/analysis`, "Statistics & SHAP")}
      </nav>
    </div>
  );
}
