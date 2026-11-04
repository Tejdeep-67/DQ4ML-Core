import { GitCompareArrows } from "lucide-react";
import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { MetricBars } from "../components/charts";
import { Card, ConditionLegend, Empty, ErrorBox, Loading, Notice, PageHeader, RecoveryBadge, Tabs, Tip } from "../components/ui";
import { CONDITIONS, engine, useEngineStatus, type CompareGroup, type StatTest } from "../engine";
import { CONDITION_LABEL, fmt, fmtP, fmtPct, ISSUE_SHORT, modelLabel, remediationLabel, severityText, TASK_LABEL } from "../lib/format";
import { useMeta } from "../lib/meta";
import { useAsync } from "../lib/useAsync";

const FACTOR_LABEL: Record<string, string> = { remediation: "remediation method", model: "model", severity: "severity", issue: "data quality issue", dataset: "dataset", target: "target", seed: "seed", repeats: "repeats", test_size: "test size" };

export default function Compare() {
  const [params] = useSearchParams();
  const ids = (params.get("ids") ?? "").split(",").filter(Boolean);
  const status = useEngineStatus();
  const res = useAsync(() => (ids.length >= 2 ? engine.compare(ids) : Promise.resolve(null)), [ids.join(",")]);

  if (ids.length < 2) return <Picker />;
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Multi-experiment comparison" title={`Comparing ${ids.length} experiments`}
        actions={<Link to={`/history?select=${ids.join(",")}`} className="btn-secondary">Change selection</Link>}>
        Experiments are grouped by task type, so classification scores are never ranked against regression errors.
        Rankings describe these runs only; they don't show that a method is best in general.
      </PageHeader>
      {res.loading && !res.data ? <Loading text={status.phase === "loading" ? "Waiting for the engine" : "Comparing"} /> : res.error ? <ErrorBox error={res.error} /> : res.data && (
        <>
          {res.data.warnings.map((w, i) => <Notice key={i} tone="warn">{w}</Notice>)}
          {res.data.skipped.length > 0 && <Notice tone="warn">{res.data.skipped.length} experiment(s) were skipped because they did not complete.</Notice>}
          {res.data.groups.map((g, i) => <Group key={i} g={g} />)}
        </>
      )}
    </div>
  );
}

function Picker() {
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Multi-experiment comparison" title="Compare experiments">
        Select two or more saved experiments in the history to compare remediation methods, models, severity levels, issues or datasets.
        You can also run a study from the experiment page, which opens here automatically.
      </PageHeader>
      <div className="card">
        <Empty icon={<GitCompareArrows className="h-5 w-5" />} title="Nothing selected yet" action={<div className="flex flex-wrap justify-center gap-2"><Link to="/history" className="btn-primary">Pick from history</Link><Link to="/experiment/new" className="btn-secondary">Run a study</Link></div>}>
          Tick the experiments you want in the history table, then press Compare.
        </Empty>
      </div>
    </div>
  );
}

function shortName(g: CompareGroup, e: CompareGroup["experiments"][number], meta: ReturnType<typeof useMeta>["meta"]) {
  const parts: string[] = [];
  const f = new Set(g.varying_factors);
  if (f.has("dataset") || f.has("target")) parts.push(e.dataset_name.split(" ")[0]);
  if (f.has("issue")) parts.push(ISSUE_SHORT[e.issue]);
  if (f.has("severity") || f.has("issue")) parts.push(severityText(e.issue, e.severity, e.severity_value).replace(/^.* · /, ""));
  if (f.has("remediation") || f.has("issue")) parts.push(remediationLabel(meta, e.issue, e.remediation));
  if (f.has("model")) parts.push(modelLabel(meta, e.model));
  if (!parts.length) parts.push(e.label || e.id.slice(0, 6));
  return parts.join(" · ");
}

function Group({ g }: { g: CompareGroup }) {
  const { meta } = useMeta();
  const [metric, setMetric] = useState(g.primary_metrics[0] ?? g.metrics[0]);
  const info = g.metric_info[metric];
  const exps = g.experiments;
  const name = (id: string) => { const e = exps.find((x) => x.id === id); return e ? shortName(g, e, meta) : id.slice(0, 6); };
  const bars = exps.map((e) => ({ metric: shortName(g, e, meta), baseline: e.metrics[metric]?.baseline ?? null, corrupted: e.metrics[metric]?.corrupted ?? null, remediated: e.metrics[metric]?.remediated ?? null }));
  const recov = exps.map((e) => ({ name: shortName(g, e, meta), value: e.recovery[metric], status: e.recovery_status[metric] }));
  const rank = g.rankings[metric];
  const vary = new Set(g.varying_factors);
  const show = { dataset: vary.has("dataset") || vary.has("target"), issue: vary.has("issue") || vary.has("severity"), rem: vary.has("remediation") || vary.has("issue"), model: vary.has("model") };
  const fixed = [
    !show.dataset && `dataset: ${exps[0].dataset_name}`,
    !show.issue && `issue: ${ISSUE_SHORT[exps[0].issue]} · ${severityText(exps[0].issue, exps[0].severity, exps[0].severity_value)}`,
    !show.rem && `remediation: ${remediationLabel(meta, exps[0].issue, exps[0].remediation)}`,
    !show.model && `model: ${modelLabel(meta, exps[0].model)}`,
  ].filter(Boolean) as string[];

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3 border-b border-line pb-3">
        <div>
          <h2 className="text-xl font-semibold">{TASK_LABEL[g.task_type]} · {exps.length} experiments</h2>
          <p className="mt-0.5 text-[13px] text-muted">Varying: {g.varying_factors.length ? g.varying_factors.map((f) => FACTOR_LABEL[f] ?? f).join(", ") : "nothing (repeat runs of the same setup)"}</p>
        </div>
        <Tabs value={metric} onChange={setMetric} options={g.metrics.map((m) => ({ value: m, label: g.metric_info[m].label }))} />
      </div>
      {[g.note, ...(g.notes ?? [])].filter(Boolean).map((n, i) => <Notice key={i} tone="warn">{n}</Notice>)}

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title={`${info.label} by condition`} subtitle={info.higher_is_better ? "Higher is better" : "Lower is better"} actions={<ConditionLegend />}>
          <MetricBars rows={bars} height={300} domain={g.task_type === "classification" ? [0, 1] : undefined} />
        </Card>
        <Card title="Recovery %" subtitle="Share of the corruption loss won back. Missing bars: recovery is not defined (no measurable loss).">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={recov} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#efede7" />
              <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#6a7480" }} tickLine={false} interval={0} />
              <YAxis tick={{ fontSize: 11, fill: "#6a7480" }} tickLine={false} axisLine={false} unit="%" width={52} />
              <ReferenceLine y={100} stroke="#3d5a8a" strokeDasharray="4 4" label={{ value: "baseline", fontSize: 10, fill: "#3d5a8a", position: "insideTopRight" }} />
              <ReferenceLine y={0} stroke="#c9c5ba" />
              <Tooltip formatter={(v) => fmtPct(v as number)} contentStyle={{ borderRadius: 8, fontSize: 12 }} />
              <Bar dataKey="value" radius={[3, 3, 0, 0]} maxBarSize={44} isAnimationActive={false}>
                {recov.map((r, i) => <Cell key={i} fill={(r.value ?? 0) < 0 ? "#b23a3a" : "#1e7a69"} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <Card title="Comparison table" subtitle={fixed.length ? `Same for all: ${fixed.join(" · ")}` : undefined} pad={false}>
        <div className="overflow-x-auto">
          <table className="table-clean">
            <thead><tr><th>Experiment</th>{show.dataset && <th>Dataset</th>}{show.issue && <th>Issue · severity</th>}{show.rem && <th>Remediation</th>}{show.model && <th>Model</th>}{CONDITIONS.map((c) => <th key={c} className="text-right">{CONDITION_LABEL[c]}</th>)}<th className="text-right">Δ vs baseline</th><th className="text-right">Recovery</th></tr></thead>
            <tbody>
              {exps.map((e) => {
                const m = e.metrics[metric] ?? {};
                const d = m.remediated !== null && m.baseline !== null && m.remediated !== undefined && m.baseline !== undefined ? m.remediated - m.baseline : null;
                return (
                  <tr key={e.id}>
                    <td className="max-w-[200px]"><Link to={`/experiments/${e.id}`} className="font-medium text-ink hover:text-accent">{shortName(g, e, meta)}</Link><div className="text-[11px] text-muted">{e.repeats} run{e.repeats > 1 ? "s" : ""} · seed {e.seed}</div></td>
                    {show.dataset && <td className="max-w-[160px] truncate text-[12.5px]">{e.dataset_name}</td>}
                    {show.issue && <td className="whitespace-nowrap text-[12.5px]">{ISSUE_SHORT[e.issue]} · {severityText(e.issue, e.severity, e.severity_value)}</td>}
                    {show.rem && <td className="text-[12.5px]">{remediationLabel(meta, e.issue, e.remediation)}</td>}
                    {show.model && <td className="text-[12.5px]">{modelLabel(meta, e.model)}</td>}
                    {CONDITIONS.map((c) => <td key={c} className="num text-right">{fmt(m[c] ?? null)}</td>)}
                    <td className="num text-right">{d === null ? "—" : `${d > 0 ? "+" : ""}${fmt(d)}`}</td>
                    <td className="text-right"><div className="num">{e.recovery[metric] !== null ? fmtPct(e.recovery[metric]) : "—"}</div><RecoveryBadge status={e.recovery_status[metric]} /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {rank && (
        <div className="grid gap-6 md:grid-cols-2">
          <Card title={`Ranking by remediated ${info.label}`} subtitle="Best first, under these exact conditions">
            <ol className="space-y-1.5 text-[13.5px]">{rank.by_remediated_score.map((id, i) => <li key={id} className="flex gap-2"><span className="num w-5 text-muted">{i + 1}.</span><Link className="hover:text-accent" to={`/experiments/${id}`}>{name(id)}</Link></li>)}</ol>
          </Card>
          <Card title="Ranking by recovery" subtitle="Experiments without a defined recovery are left out">
            {rank.by_recovery.length ? <ol className="space-y-1.5 text-[13.5px]">{rank.by_recovery.map((id, i) => <li key={id} className="flex gap-2"><span className="num w-5 text-muted">{i + 1}.</span><Link className="hover:text-accent" to={`/experiments/${id}`}>{name(id)}</Link></li>)}</ol> : <p className="text-sm text-muted">Recovery is not defined for any of these experiments on this metric.</p>}
          </Card>
        </div>
      )}

      <Card title="Pairwise significance" subtitle={g.pairwise.note ?? "Remediated models compared with each other"}>
        <PairTable title="McNemar on run-1 predictions (same test rows)" tests={g.pairwise.mcnemar_run1} tip="Only valid when both experiments used the same test rows (same dataset, seed and test size)." />
        <div className="h-5" />
        <PairTable title="Wilcoxon signed-rank across runs (paired by seed)" tests={g.pairwise.wilcoxon_across_runs} tip="Needs at least 6 paired runs with non-zero differences to reach p < 0.05." />
      </Card>
    </section>
  );
}

function PairTable({ title, tests, tip }: { title: string; tests: StatTest[]; tip: string }) {
  return (
    <div>
      <div className="mb-2 flex items-center gap-1.5 text-[13px] font-semibold text-ink">{title} <Tip text={tip} /></div>
      {tests.length === 0 ? <p className="text-[13px] text-muted">No compatible pairs for this test.</p> : (
        <div className="overflow-x-auto">
          <table className="table-clean">
            <thead><tr><th>Pair</th><th className="text-right">p</th><th className="text-right">Holm p</th><th>Result</th></tr></thead>
            <tbody>
              {tests.map((t, i) => (
                <tr key={i}>
                  <td className="text-[12.5px]">{t.comparison}</td>
                  <td className="num text-right">{t.applicable ? fmtP(t.p_value) : "—"}</td>
                  <td className="num text-right">{t.applicable && t.p_holm !== undefined ? fmtP(t.p_holm) : "—"}</td>
                  <td className="min-w-[240px] text-[12px] text-ink-2">{t.applicable ? (t.significant ? "significant · " : "not significant · ") : "not applicable · "}<span className="text-muted">{t.interpretation}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
