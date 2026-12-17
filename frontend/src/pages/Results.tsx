import { ArrowDownRight, ArrowRight, ArrowUpRight, GitCompareArrows } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ConfusionMatrix, MetricBars, PredScatter, RocChart, RunsChart } from "../components/charts";
import { ArrowLeft } from "lucide-react";
import { ExperimentHeader } from "../components/ExperimentHeader";
import { StudyResultsView } from "../components/StudyResultsView";
import { Card, ConditionDot, ConditionLegend, ErrorBox, KV, Loading, Notice, RecoveryBadge, Tabs, Tip } from "../components/ui";
import { CONDITIONS, type Condition, type Experiment, type MetricComparison } from "../engine";
import {
  CONDITION_COLOR, CONDITION_HINT, CONDITION_LABEL, fmt, fmtInt, fmtPct, fmtSigned, ISSUE_LABEL, modelLabel, remediationLabel, severityText,
} from "../lib/format";
import { useMeta } from "../lib/meta";
import { useExperiment } from "../lib/useExperiment";

export default function Results() {
  const { id = "" } = useParams();
  const exp = useExperiment(id);
  if (exp.loading && !exp.data) return <Loading text={exp.waiting ? "Waiting for the Python engine to open your saved experiment" : "Loading experiment"} />;
  if (exp.error) return <ErrorBox error={exp.error} title="Experiment not available" action={<Link to="/history" className="btn-secondary">Open history</Link>} />;
  const e = exp.data!;
  const isPaperStudy = (e.result as unknown as { kind?: string } | null)?.kind === "paper_study";
  if (isPaperStudy) {
    return (
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <Link to="/history" className="btn-ghost text-xs px-2.5 py-1.5">
            <ArrowLeft className="h-3.5 w-3.5" /> Back to History
          </Link>
          <Link to="/" className="btn-secondary text-xs px-3 py-1.5">
            New Controlled Experiment
          </Link>
        </div>
        <StudyResultsView experiment={e} />
      </div>
    );
  }
  return (
    <div>
      <ExperimentHeader e={e} />
      {e.status === "failed" || !e.result ? <Failed e={e} /> : <ResultsBody e={e} />}
    </div>
  );
}

function Failed({ e }: { e: Experiment }) {
  return (
    <div className="space-y-6">
      <ErrorBox error={e.error ?? "The experiment did not finish."} title="This experiment failed" />
      <ConfigCard e={e} />
    </div>
  );
}

function Delta({ v, higher, digits = 4 }: { v: number | null | undefined; higher: boolean; digits?: number }) {
  if (v === null || v === undefined || !Number.isFinite(v)) return <span className="text-muted">—</span>;
  const good = higher ? v > 0 : v < 0;
  const Icon = v > 0 ? ArrowUpRight : v < 0 ? ArrowDownRight : ArrowRight;
  return <span className={`num inline-flex items-center gap-0.5 ${v === 0 ? "text-muted" : good ? "text-rem" : "text-corr"}`}><Icon className="h-3.5 w-3.5" />{fmtSigned(v, digits)}</span>;
}

function ResultsBody({ e }: { e: Experiment }) {
  const { meta } = useMeta();
  const r = e.result!;
  const primary = r.primary_metric;
  const pc = r.comparison[primary];
  const metrics = Object.keys(r.comparison);
  const isCls = r.task_type === "classification";
  const n = e.repeats;

  return (
    <div className="space-y-6">
      {/* headline */}
      <div className="grid gap-4 lg:grid-cols-[1fr_1fr_1fr_1.15fr]">
        {CONDITIONS.map((c) => {
          const s = r.summary[c][primary];
          return (
            <div key={c} className="card relative overflow-hidden p-5">
              <div className="absolute inset-x-0 top-0 h-1" style={{ background: CONDITION_COLOR[c] }} />
              <div className="flex items-center gap-2 text-[13px] font-semibold text-ink"><ConditionDot c={c} />{CONDITION_LABEL[c]}</div>
              <div className="mt-0.5 text-[12px] text-muted">{CONDITION_HINT[c]}</div>
              <div className="num mt-3 text-[1.9rem] leading-none text-ink">{fmt(s?.mean, 4)}</div>
              <div className="mt-1.5 text-[12px] text-muted">{pc.label}{n > 1 && s?.std !== null ? <> · mean ± {fmt(s.std, 4)} over {n} runs{s.median !== undefined && <>, median {fmt(s.median, 4)}</>}</> : null}</div>
              {c !== "baseline" && (
                <div className="mt-2 text-[12.5px]">vs baseline <Delta v={c === "corrupted" ? pc.corrupted_minus_baseline : pc.remediated_minus_baseline} higher={pc.higher_is_better} /></div>
              )}
              {c === "baseline" && <div className="mt-2 text-[12.5px] text-muted">{fmtInt(r.conditions.baseline.train_rows)} training rows</div>}
            </div>
          );
        })}
        <div className="card flex flex-col justify-between p-5" style={{ background: "linear-gradient(180deg,#fff, #fbfaf7)" }}>
          <div>
            <div className="flex items-center gap-1.5 text-[13px] font-semibold text-ink">Recovery <Tip text="(remediated − corrupted) ÷ (baseline − corrupted) × 100 for scores; the mirror formula for errors. Not shown when corruption caused no measurable loss." /></div>
            <div className="num mt-3 text-[2.2rem] leading-none text-ink">{pc.recovery.value !== null ? fmtPct(pc.recovery.value, 1) : "—"}</div>
            <div className="mt-2"><RecoveryBadge status={pc.recovery.status} /></div>
          </div>
          <p className="mt-3 text-[12.5px] leading-snug text-ink-2">{pc.recovery.note}</p>
        </div>
      </div>

      <LossRecoveryStrip c={pc} />
      <SkewNotice e={e} />

      <Card title="All metrics" subtitle={`${n > 1 ? `Mean over ${n} runs with different seeds` : "Single run"}; evaluated on the same clean test rows (${fmtInt(r.split.test_rows)} rows, fingerprint ${r.split.test_fingerprint.slice(0, 10)})`} actions={<ConditionLegend />}>
        <div className="space-y-6">
          <MetricChartBlock e={e} />
          <div className="overflow-x-auto">
            <table className="table-clean">
              <thead><tr><th>Metric</th>{CONDITIONS.map((c) => <th key={c} className="text-right">{CONDITION_LABEL[c]}</th>)}<th className="text-right">Recovery</th></tr></thead>
              <tbody>
                {metrics.map((m) => {
                  const x = r.comparison[m];
                  return (
                    <tr key={m} className={m === primary ? "bg-base-soft/30" : ""}>
                      <td className="whitespace-nowrap font-medium">{x.label}{m === primary && <span className="chip ml-1.5">primary</span>}<div className="text-[11px] font-normal text-muted">{x.higher_is_better ? "higher is better" : "lower is better"}</div></td>
                      {CONDITIONS.map((c) => (
                        <td key={c} className="num text-right">{fmt(x[c])}{n > 1 && r.summary[c][m]?.std ? <><div className="whitespace-nowrap text-[10.5px] text-muted">± {fmt(r.summary[c][m].std, 4)}</div>{r.summary[c][m].median !== undefined && <div className="whitespace-nowrap text-[10.5px] text-muted">med {fmt(r.summary[c][m].median, 4)}</div>}</> : null}</td>
                      ))}
                      <td className="text-right"><div className="num">{x.recovery.value !== null ? fmtPct(x.recovery.value) : "—"}</div><RecoveryBadge status={x.recovery.status} className="mt-0.5" /></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </Card>

      {n > 1 && r.statistics.across_runs.values && (
        <Card title={`${pc.label} in each run`} subtitle="Each run re-draws the split, the corruption and the model seed; the three conditions always share them within a run.">
          <RunsChart values={r.statistics.across_runs.values} />
        </Card>
      )}

      {isCls ? <ClassificationDetail e={e} /> : <RegressionDetail e={e} />}

      <div className="grid gap-6 lg:grid-cols-2">
        <DataChangesCard e={e} />
        <RemediationCard e={e} />
      </div>

      <ConfigCard e={e} />

      <div className="flex flex-col gap-3 rounded-xl border border-line bg-surface p-5 sm:flex-row sm:items-center">
        <div className="flex-1 text-[14px] text-ink-2">Next: check whether these differences are statistically meaningful and how each model uses the features.</div>
        <div className="flex gap-2">
          <Link to={`/experiments/${e.id}/analysis`} className="btn-primary">Statistics &amp; SHAP <ArrowRight className="h-4 w-4" /></Link>
          <Link to={`/history?select=${e.id}`} className="btn-secondary"><GitCompareArrows className="h-4 w-4" /> Compare</Link>
        </div>
      </div>
      <p className="text-[12px] text-muted">
        Results are specific to this dataset, split protocol, severity and model ({ISSUE_LABEL[e.issue]}, {severityText(e.issue, e.severity, e.severity_value)}, {remediationLabel(meta, e.issue, e.remediation)}, {modelLabel(meta, e.model)}).
        They do not show that a remediation technique is better in general.
      </p>
    </div>
  );
}

function SkewNotice({ e }: { e: Experiment }) {
  const r = e.result!;
  const pm = r.primary_metric;
  if (e.repeats < 3) return null;
  const odd = CONDITIONS.filter((c) => {
    const s = r.summary[c][pm];
    if (s?.mean === null || s?.median === undefined || !s.std) return false;
    const scale = Math.max(Math.abs(s.median), 1e-9);
    return Math.abs(s.mean - s.median) / scale > 0.25;
  });
  if (!odd.length) return null;
  return (
    <Notice tone="warn">
      For {odd.map((c) => CONDITION_LABEL[c]).join(", ")} the mean {r.comparison[pm].label} is far from the median across runs, so one or two runs
      behaved very differently (for example an unusual test row that a linear model extrapolates badly). Check the per-run chart before drawing conclusions.
    </Notice>
  );
}

function MetricChartBlock({ e }: { e: Experiment }) {
  const r = e.result!;
  const isCls = r.task_type === "classification";
  const rows = Object.values(r.comparison)
    .filter((x) => (isCls ? true : x.metric === "r2"))
    .map((x) => ({ metric: x.label.replace("Balanced accuracy", "Bal. acc."), baseline: x.baseline, corrupted: x.corrupted, remediated: x.remediated }));
  const errRows = isCls ? [] : Object.values(r.comparison).filter((x) => x.metric !== "r2" && x.metric !== "mse")
    .map((x) => ({ metric: x.label, baseline: x.baseline, corrupted: x.corrupted, remediated: x.remediated }));
  if (isCls) return <MetricBars rows={rows} domain={[0, 1]} height={280} />;
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <div><div className="mb-1 text-[12px] text-muted">Errors (lower is better)</div><MetricBars rows={errRows} height={240} /></div>
      <div><div className="mb-1 text-[12px] text-muted">R² (higher is better)</div><MetricBars rows={rows} height={240} domain={[Math.min(0, ...rows.flatMap((x) => [x.baseline ?? 0, x.corrupted ?? 0, x.remediated ?? 0])), 1]} /></div>
    </div>
  );
}

function LossRecoveryStrip({ c }: { c: MetricComparison }) {
  if (c.baseline === null || c.corrupted === null || c.remediated === null) return null;
  const base = c.baseline;
  const vals = [c.baseline, c.corrupted, c.remediated];
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.12 || Math.abs(hi) * 0.01 || 0.01;
  const a = lo - pad, b = hi + pad;
  // draw "better" to the right whatever the metric direction
  const pos = (v: number) => { const t = (v - a) / (b - a); return `${(c.higher_is_better ? t : 1 - t) * 100}%`; };
  return (
    <div className="card p-5">
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <div className="text-[13px] font-semibold text-ink">{c.label}: what corruption cost and what remediation won back</div>
        <div className="text-[12px] text-muted">worse ← → better</div>
      </div>
      <div className="space-y-2.5">
        {(["baseline", "corrupted", "remediated"] as Condition[]).map((k) => (
          <div key={k} className="grid grid-cols-[96px_1fr_64px] items-center gap-3 text-[12.5px] sm:grid-cols-[120px_1fr_72px]">
            <span className="inline-flex items-center gap-1.5 text-ink-2"><ConditionDot c={k} />{CONDITION_LABEL[k]}</span>
            <div className="relative h-3">
              <div className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 bg-line" />
              <div className="absolute top-1/2 h-px -translate-y-1/2" style={{ left: `min(${pos(base)}, ${pos(c[k] as number)})`, right: `calc(100% - max(${pos(base)}, ${pos(c[k] as number)}))`, background: CONDITION_COLOR[k], opacity: 0.45, height: 3 }} />
              <div className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow" style={{ left: pos(c[k] as number), background: CONDITION_COLOR[k] }} />
              {k !== "baseline" && <div className="absolute top-1/2 h-4 w-px -translate-y-1/2 bg-base/40" style={{ left: pos(base) }} />}
            </div>
            <span className="num text-right text-ink">{fmt(c[k], 4)}</span>
          </div>
        ))}
      </div>
      <div className="mt-4 grid gap-2 border-t border-line-2 pt-3 text-[13px] sm:grid-cols-3">
        <div><span className="text-muted">Lost to corruption: </span><Delta v={c.corrupted_minus_baseline} higher={c.higher_is_better} />{c.corrupted_pct_change !== null && c.corrupted_pct_change !== undefined && <span className="text-muted"> ({fmtSigned(c.corrupted_pct_change, 1)}%)</span>}</div>
        <div><span className="text-muted">Won back by remediation: </span><Delta v={c.remediated_minus_corrupted} higher={c.higher_is_better} /></div>
        <div><span className="text-muted">Remediated vs baseline: </span><Delta v={c.remediated_minus_baseline} higher={c.higher_is_better} /></div>
      </div>
    </div>
  );
}

function ClassificationDetail({ e }: { e: Experiment }) {
  const r = e.result!;
  const [view, setView] = useState<"cm" | "class" | "roc">("cm");
  const hasRoc = CONDITIONS.some((c) => r.conditions[c].roc_curve);
  return (
    <Card title="Classification detail (run 1)" subtitle="Confusion matrices, per-class scores and ROC curves on the clean test partition"
      actions={<Tabs value={view} onChange={setView} options={[{ value: "cm", label: "Confusion" }, { value: "class", label: "Per class" }, ...(hasRoc ? [{ value: "roc" as const, label: "ROC" }] : [])]} />}>
      {view === "cm" && (
        <div className="grid gap-6 md:grid-cols-3">
          {CONDITIONS.map((c) => {
            const cm = r.conditions[c].confusion_matrix;
            return (
              <div key={c}>
                <div className="mb-2 flex items-center justify-center gap-1.5 text-[13px] font-semibold"><ConditionDot c={c} />{CONDITION_LABEL[c]}</div>
                {cm ? <ConfusionMatrix labels={cm.labels} matrix={cm.matrix} color={CONDITION_COLOR[c]} /> : <div className="text-center text-sm text-muted">—</div>}
              </div>
            );
          })}
        </div>
      )}
      {view === "class" && (
        <div className="overflow-x-auto">
          <table className="table-clean">
            <thead><tr><th>Class</th><th className="text-right">Support</th>{CONDITIONS.map((c) => <th key={c} className="text-right">{CONDITION_LABEL[c]} F1</th>)}{CONDITIONS.map((c) => <th key={c + "r"} className="text-right">{CONDITION_LABEL[c]} recall</th>)}</tr></thead>
            <tbody>
              {(r.conditions.baseline.per_class ?? []).map((pc, i) => (
                <tr key={pc.label}>
                  <td className="font-medium">{pc.label}{pc.label === r.preparation.positive_label && <span className="chip ml-1.5">positive</span>}</td>
                  <td className="num text-right">{pc.support}</td>
                  {CONDITIONS.map((c) => <td key={c} className="num text-right">{fmt(r.conditions[c].per_class?.[i]?.f1, 3)}</td>)}
                  {CONDITIONS.map((c) => <td key={c + "r"} className="num text-right">{fmt(r.conditions[c].per_class?.[i]?.recall, 3)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
          {r.conditions.baseline.averaging && <p className="mt-2 text-[12px] text-muted">Summary metrics use {r.conditions.baseline.averaging} averaging.</p>}
        </div>
      )}
      {view === "roc" && <><RocChart curves={Object.fromEntries(CONDITIONS.map((c) => [c, r.conditions[c].roc_curve]))} /><div className="mt-2 flex justify-center"><ConditionLegend /></div></>}
      {CONDITIONS.some((c) => r.conditions[c].notes.length) && (
        <ul className="mt-4 space-y-1 text-[12px] text-muted">{CONDITIONS.flatMap((c) => r.conditions[c].notes.map((note, i) => <li key={c + i}>{CONDITION_LABEL[c]}: {note}</li>))}</ul>
      )}
    </Card>
  );
}

function RegressionDetail({ e }: { e: Experiment }) {
  const r = e.result!;
  return (
    <Card title="Predicted vs actual (run 1)" subtitle="Each dot is a clean test row; the dashed line is a perfect prediction">
      <div className="grid gap-6 md:grid-cols-3">
        {CONDITIONS.map((c) => (
          <div key={c}>
            <div className="mb-1 flex items-center gap-1.5 text-[13px] font-semibold"><ConditionDot c={c} />{CONDITION_LABEL[c]}</div>
            {r.conditions[c].scatter ? <PredScatter data={r.conditions[c].scatter!} color={CONDITION_COLOR[c]} height={220} /> : <div className="text-sm text-muted">—</div>}
            {r.conditions[c].abs_error_quantiles && (
              <div className="num mt-1 text-[11.5px] text-muted">|error| median {fmt(r.conditions[c].abs_error_quantiles!.p50, 3)} · p90 {fmt(r.conditions[c].abs_error_quantiles!.p90, 3)} · max {fmt(r.conditions[c].abs_error_quantiles!.max, 3)}</div>
            )}
          </div>
        ))}
      </div>
    </Card>
  );
}

function DataChangesCard({ e }: { e: Experiment }) {
  const r = e.result!;
  const c = r.corruption as Record<string, unknown>;
  const rows = CONDITIONS.map((k) => ({ k, rows: r.conditions[k].train_rows, feats: r.conditions[k].features_used, dist: r.conditions[k].train_class_distribution }));
  const items: [string, string][] = [];
  if (e.issue === "missing") {
    items.push(["Cells set to missing", `${fmtInt(c.cells_modified as number)} of ${fmtInt(c.cells_in_selected_columns as number)} (${fmtPct((c.actual_rate as number) * 100)})`]);
    items.push(["Rows with any missing value", fmtInt(c.rows_with_any_missing as number)]);
    items.push(["Pattern", String(c.strategy) === "columnwise" ? "same rate per column (MCAR)" : "random cells (MCAR)"]);
  } else if (e.issue === "outliers") {
    items.push(["Cells pushed out of range", `${fmtInt(c.cells_modified as number)} (${fmtPct((c.actual_rate as number) * 100)})`]);
    items.push(["Method", `${String(c.method)}, magnitude ${String(c.magnitude)}`]);
  } else {
    items.push(["Reduced class", String(c.minority_class)]);
    items.push(["Ratio before → after", `${String(c.ratio_before)}:1 → ${String(c.achieved_ratio)}:1`]);
    items.push(["Training rows removed", fmtInt(c.rows_removed as number)]);
  }
  return (
    <Card title="Training data in each condition" subtitle="Run 1. The test partition is the same clean rows in every condition.">
      <KV cols={1} items={items} />
      <div className="mt-4 overflow-x-auto">
        <table className="table-clean">
          <thead><tr><th>Condition</th><th className="text-right">Training rows</th><th className="text-right">Features</th>{rows[0].dist && <th>Class distribution</th>}</tr></thead>
          <tbody>
            {rows.map((x) => (
              <tr key={x.k}>
                <td><span className="inline-flex items-center gap-1.5"><ConditionDot c={x.k} />{CONDITION_LABEL[x.k]}</span></td>
                <td className="num text-right">{fmtInt(x.rows)}</td>
                <td className="num text-right">{x.feats}</td>
                {x.dist && <td className="text-[12px] text-ink-2">{Object.entries(x.dist).map(([l, v]) => `${l}: ${v}`).join(" · ")}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function RemediationCard({ e }: { e: Experiment }) {
  const r = (e.result!.remediation ?? {}) as Record<string, unknown>;
  const items: [string, string][] = [["Technique", String(r.label ?? e.remediation)]];
  const params = r.params as Record<string, unknown> | undefined;
  if (params && Object.keys(params).length) items.push(["Parameters", Object.entries(params).map(([k, v]) => `${k} = ${v}`).join(", ")]);
  const add = (k: string, label: string, f: (v: number) => string = fmtInt) => { if (typeof r[k] === "number") items.push([label, f(r[k] as number)]); };
  add("cells_imputed", "Cells imputed");
  add("missing_cells_after", "Missing cells left");
  add("rows_added", "Rows added (synthetic or duplicated)");
  add("rows_removed", "Rows removed");
  add("values_outside_fences", "Values outside the IQR fences");
  add("values_changed", "Values changed");
  add("rows_removed_pct", "Rows removed (%)", (v) => `${v}%`);
  add("train_rows_after", "Training rows after");
  if (Array.isArray(r.columns_removed) && r.columns_removed.length) items.push(["Columns removed", (r.columns_removed as string[]).join(", ")]);
  if (r.variant) items.push(["Variant", String(r.variant)]);
  if (r.fences_fitted_on) items.push(["Fences fitted on", String(r.fences_fitted_on)]);
  if (r.applied_to) items.push(["Applied to", String(r.applied_to)]);
  if (r.k_neighbors_used !== undefined) items.push(["Neighbours used", String(r.k_neighbors_used)]);
  return (
    <Card title="Remediation statistics" subtitle="Fitted on the corrupted training partition only (run 1)">
      <KV cols={2} items={items} />
      {typeof r.note === "string" && <Notice className="mt-4">{r.note}</Notice>}
    </Card>
  );
}

export function ConfigCard({ e }: { e: Experiment }) {
  const { meta } = useMeta();
  const cfg = e.config;
  const mp = Object.entries(cfg.model.params ?? {});
  const items: [string, React.ReactNode][] = useMemo(() => [
    ["Dataset", <>{e.dataset_meta?.name ?? e.dataset_name} <span className="text-muted">({fmtInt(e.dataset_meta?.rows)} × {e.dataset_meta?.columns}, sha256 {e.dataset_meta?.sha256?.slice(0, 10)}…)</span></>],
    ["Target / task", `${cfg.target} · ${cfg.task_type}`],
    ["Issue / severity", `${ISSUE_LABEL[cfg.issue]} · ${severityText(cfg.issue, e.severity, e.severity_value)}`],
    ["Corruption settings", Object.entries(cfg.corruption).filter(([k, v]) => !["mode", "severity", "value", "columns"].includes(k) && v !== null && v !== undefined).map(([k, v]) => `${k}: ${v}`).join(", ") || "—"],
    ["Corrupted columns", cfg.corruption.columns ? `${(cfg.corruption.columns as string[]).length} column(s)` : "—"],
    ["Remediation", `${remediationLabel(meta, cfg.issue, cfg.remediation.method)}${Object.keys(cfg.remediation.params ?? {}).length ? ` (${Object.entries(cfg.remediation.params ?? {}).map(([k, v]) => `${k}=${v}`).join(", ")})` : ""}`],
    ["Model", `${modelLabel(meta, cfg.model.name)}${mp.length ? ` (${mp.map(([k, v]) => `${k}=${v ?? "none"}`).join(", ")})` : ""}`],
    ["Split", `${cfg.split.test_size * 100}% test, ${cfg.split.stratified ? "stratified, " : ""}seed ${cfg.split.seed}`],
    ["Repeats", `${cfg.repeats ?? 1} (seeds ${cfg.split.seed}–${cfg.split.seed + (cfg.repeats ?? 1) - 1})`],
    ["Primary metric", cfg.primary_metric ?? "—"],
    ...(cfg.positive_label ? [["Positive class", cfg.positive_label] as [string, string]] : []),
    ["Software", e.result ? Object.entries(e.result.versions).filter(([, v]) => v).map(([k, v]) => `${k} ${v}`).join(" · ") : "—"],
  ], [e, cfg, meta, mp]);
  return (
    <Card title="Experiment configuration" subtitle="Everything needed to reproduce this run">
      <KV cols={2} items={items} />
    </Card>
  );
}
