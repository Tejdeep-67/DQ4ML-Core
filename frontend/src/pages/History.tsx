import { GitCompareArrows, History as HistoryIcon, Search, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Card, Empty, ErrorBox, Loading, PageHeader, RecoveryBadge, StatusBadge } from "../components/ui";
import { engine, useEngineStatus, type HistoryFilters } from "../engine";
import { fmt, fmtDate, fmtPct, ISSUE_LABEL, ISSUE_SHORT, modelLabel, remediationLabel, severityText, TASK_LABEL } from "../lib/format";
import { useMeta } from "../lib/meta";
import { useAsync } from "../lib/useAsync";

export default function History() {
  const { meta } = useMeta();
  const status = useEngineStatus();
  const nav = useNavigate();
  const [params] = useSearchParams();
  const [filters, setFilters] = useState<HistoryFilters>({});
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<string[]>(() => (params.get("select") ? params.get("select")!.split(",") : []));
  const [err, setErr] = useState<Error | null>(null);

  useEffect(() => {
    const t = setTimeout(() => setFilters((f) => ({ ...f, search: search.trim() || undefined })), 250);
    return () => clearTimeout(t);
  }, [search]);
  const list = useAsync(() => engine.history(filters), [JSON.stringify(filters)]);
  const rows = list.data ?? [];
  const selectedRows = useMemo(() => rows.filter((r) => selected.includes(r.id)), [rows, selected]);
  const mixedTasks = new Set(selectedRows.map((r) => r.task_type)).size > 1;

  const toggle = (id: string) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));
  const remove = async (id: string) => {
    if (!confirm("Delete this experiment?")) return;
    try { await engine.deleteExperiment(id); setSelected((s) => s.filter((x) => x !== id)); list.reload(); } catch (e) { setErr(e as Error); }
  };
  const clearAll = async () => {
    if (!confirm(`Delete all ${rows.length} saved experiments? This cannot be undone.`)) return;
    try { await engine.clearHistory(); setSelected([]); list.reload(); } catch (e) { setErr(e as Error); }
  };
  const set = (k: keyof HistoryFilters, v: string) => setFilters((f) => ({ ...f, [k]: v || undefined }));

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Saved experiments" title="Experiment history"
        actions={rows.length > 0 ? <button className="btn-danger" onClick={clearAll}><Trash2 className="h-4 w-4" /> Clear history</button> : undefined}>
        Every experiment is saved with its configuration, metrics and statistical results
        {status.kind === "browser" ? " in this browser's local database. Nothing is uploaded or shared." : " in the server's SQLite database, scoped to this browser."}
      </PageHeader>
      <ErrorBox error={err} />

      <div className="card flex flex-col gap-3 p-3 md:flex-row md:items-center">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
          <input className="input pl-9" placeholder="Search dataset, target, remediation, model or label" value={search} onChange={(e) => setSearch(e.target.value)} aria-label="Search history" />
        </div>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <select className="input" value={filters.issue ?? ""} onChange={(e) => set("issue", e.target.value)} aria-label="Issue"><option value="">All issues</option>{Object.entries(ISSUE_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
          <select className="input" value={filters.task_type ?? ""} onChange={(e) => set("task_type", e.target.value)} aria-label="Task"><option value="">All tasks</option><option value="classification">Classification</option><option value="regression">Regression</option></select>
          <select className="input" value={filters.model ?? ""} onChange={(e) => set("model", e.target.value)} aria-label="Model"><option value="">All models</option>{meta && Object.entries(meta.models).map(([k, m]) => <option key={k} value={k}>{m.label}</option>)}</select>
          <select className="input" value={filters.status ?? ""} onChange={(e) => set("status", e.target.value)} aria-label="Status"><option value="">Any status</option><option value="completed">Completed</option><option value="failed">Failed</option></select>
        </div>
      </div>

      {selected.length > 0 && (
        <div className="sticky top-16 z-20 flex flex-wrap items-center gap-3 rounded-xl border border-navy/30 bg-base-soft/95 px-4 py-2.5 text-[13px] backdrop-blur">
          <span className="font-medium text-ink">{selected.length} selected</span>
          {mixedTasks && <span className="text-warn">Classification and regression are compared in separate groups.</span>}
          <div className="ml-auto flex gap-2">
            <button className="btn-ghost px-3 py-1.5" onClick={() => setSelected([])}>Clear</button>
            <button className="btn-primary px-3 py-1.5" disabled={selected.length < 2} onClick={() => nav(`/compare?ids=${selected.join(",")}`)}><GitCompareArrows className="h-4 w-4" /> Compare{selected.length < 2 ? " (pick 2+)" : ""}</button>
          </div>
        </div>
      )}

      <Card pad={false}>
        {list.loading && !list.data ? <div className="px-6"><Loading text={status.phase === "loading" ? "Waiting for the engine" : "Loading"} /></div> : list.error ? <div className="p-5"><ErrorBox error={list.error} /></div> : rows.length === 0 ? (
          <Empty icon={<HistoryIcon className="h-5 w-5" />} title={Object.values(filters).some(Boolean) ? "No experiments match these filters" : "No saved experiments yet"}
            action={<Link to="/" className="btn-primary">Run Controlled Experiment</Link>}>Completed and failed experiments appear here automatically.</Empty>
        ) : (
          <>
            <div className="hidden overflow-x-auto md:block">
              <table className="table-clean">
                <thead><tr><th className="w-8" /><th>Experiment</th><th>Issue · severity</th><th>Remediation</th><th>Model</th><th className="text-right">Primary metric (B → C → R)</th><th className="text-right">Recovery</th><th>Date</th><th /></tr></thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.id} className={selected.includes(r.id) ? "bg-base-soft/40" : "hover:bg-paper/50"}>
                      <td><input type="checkbox" checked={selected.includes(r.id)} onChange={() => toggle(r.id)} aria-label="Select for comparison" /></td>
                      <td className="max-w-[230px]"><Link to={`/experiments/${r.id}`} className="font-medium text-ink hover:text-accent">{r.label || r.dataset_name}</Link><div className="truncate text-[11.5px] text-muted">{r.label ? `${r.dataset_name} · ` : ""}{TASK_LABEL[r.task_type]} · {r.target} · {r.repeats} run{r.repeats > 1 ? "s" : ""}</div></td>
                      <td className="whitespace-nowrap">{ISSUE_SHORT[r.issue]}<div className="text-[11.5px] text-muted">{severityText(r.issue, r.severity, r.severity_value)}</div></td>
                      <td>{remediationLabel(meta, r.issue, r.remediation)}</td>
                      <td className="whitespace-nowrap">{modelLabel(meta, r.model)}</td>
                      <td className="num whitespace-nowrap text-right">{r.status === "completed" ? <>{fmt(r.baseline_score, 3)} → <span className="text-corr">{fmt(r.corrupted_score, 3)}</span> → <span className="text-rem">{fmt(r.remediated_score, 3)}</span><div className="text-[11px] text-muted">{r.primary_metric.toUpperCase()}</div></> : <StatusBadge status={r.status} />}</td>
                      <td className="text-right">{r.status === "completed" && <><div className="num">{r.recovery_pct !== null ? fmtPct(r.recovery_pct, 0) : "—"}</div><RecoveryBadge status={r.recovery_status} /></>}</td>
                      <td className="whitespace-nowrap text-[12px] text-muted">{fmtDate(r.created_at)}</td>
                      <td><button className="btn-ghost px-2 py-1" onClick={() => remove(r.id)} aria-label="Delete experiment"><Trash2 className="h-4 w-4" /></button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <ul className="divide-y divide-line-2 md:hidden">
              {rows.map((r) => (
                <li key={r.id} className={`flex gap-3 px-4 py-3.5 ${selected.includes(r.id) ? "bg-base-soft/40" : ""}`}>
                  <input type="checkbox" className="mt-1" checked={selected.includes(r.id)} onChange={() => toggle(r.id)} aria-label="Select for comparison" />
                  <Link to={`/experiments/${r.id}`} className="min-w-0 flex-1">
                    <div className="truncate font-medium text-ink">{r.label || r.dataset_name}</div>
                    <div className="truncate text-[12px] text-muted">{ISSUE_SHORT[r.issue]} ({severityText(r.issue, r.severity, r.severity_value)}) · {remediationLabel(meta, r.issue, r.remediation)} · {modelLabel(meta, r.model)}</div>
                    <div className="mt-1.5 flex items-center gap-2 text-[12px]">
                      {r.status === "completed" ? <><span className="num">{r.primary_metric.toUpperCase()} {fmt(r.baseline_score, 3)} → <span className="text-corr">{fmt(r.corrupted_score, 3)}</span> → <span className="text-rem">{fmt(r.remediated_score, 3)}</span></span><RecoveryBadge status={r.recovery_status} /></> : <StatusBadge status={r.status} />}
                    </div>
                  </Link>
                </li>
              ))}
            </ul>
          </>
        )}
      </Card>
    </div>
  );
}
