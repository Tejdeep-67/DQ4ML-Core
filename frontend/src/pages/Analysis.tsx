import { Fragment, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Beeswarm, ShapCompare } from "../components/charts";
import { ExperimentHeader } from "../components/ExperimentHeader";
import { Card, ConditionDot, ErrorBox, Loading, Notice, Tabs, Tip } from "../components/ui";
import { CONDITIONS, type Condition, type Experiment, type StatTest } from "../engine";
import { CONDITION_LABEL, fmt, fmtP, fmtPct, ISSUE_LABEL, modelLabel, recoveryText, remediationLabel, severityText } from "../lib/format";
import { useMeta } from "../lib/meta";
import { useExperiment } from "../lib/useExperiment";

export default function Analysis() {
  const { id = "" } = useParams();
  const exp = useExperiment(id);
  if (exp.loading && !exp.data) return <Loading text={exp.waiting ? "Waiting for the Python engine to open your saved experiment" : "Loading experiment"} />;
  if (exp.error) return <ErrorBox error={exp.error} title="Experiment not available" action={<Link to="/history" className="btn-secondary">Open history</Link>} />;
  const e = exp.data!;
  return (
    <div>
      <ExperimentHeader e={e} />
      {!e.result ? <ErrorBox error={e.error ?? "No results were saved for this experiment."} title="Nothing to analyse" /> : (
        <div className="space-y-6">
          <Interpretation e={e} />
          <PerRowTests e={e} />
          <AcrossRuns e={e} />
          <ShapSection e={e} />
        </div>
      )}
    </div>
  );
}

function sigText(t: StatTest) {
  if (!t.applicable) return <span className="text-muted">not applicable</span>;
  return t.significant ? <span className="font-medium text-ink">significant</span> : <span className="text-ink-2">not significant</span>;
}

function TestTable({ tests, kind }: { tests: StatTest[]; kind: "mcnemar" | "wilcoxon" | "runs" }) {
  return (
    <div className="overflow-x-auto">
      <table className="table-clean">
        <thead>
          <tr>
            <th>Comparison</th>
            <th>Test</th>
            {kind === "mcnemar" && <th className="text-right">Discordant pairs <Tip text="Test rows where exactly one of the two models is correct. McNemar's test uses only these rows." /></th>}
            {kind !== "mcnemar" && <th className="text-right">{kind === "runs" ? "Pairs (runs)" : "Pairs (rows)"}</th>}
            <th className="text-right">Statistic</th>
            <th className="text-right">p</th>
            <th className="text-right">Holm p <Tip text="p-values adjusted with the Holm–Bonferroni method across the three comparisons, so the family-wise error rate stays at 5%." /></th>
            <th>Result (α = 0.05)</th>
          </tr>
        </thead>
        <tbody>
          {tests.map((t, i) => (
            <tr key={i}>
              <td className="whitespace-nowrap font-medium">{t.comparison}</td>
              <td className="text-[12.5px]">{t.test}{t.variant && <div className="text-[11px] text-muted">{t.variant}</div>}</td>
              {kind === "mcnemar" ? (
                <td className="num text-right">{t.discordant_pairs ?? "—"}<div className="text-[10.5px] text-muted">of {t.n_test_rows} rows</div></td>
              ) : (
                <td className="num text-right">{t.n_pairs ?? "—"}{t.nonzero_differences !== undefined && <div className="text-[10.5px] text-muted">{t.nonzero_differences} non-zero</div>}</td>
              )}
              <td className="num text-right">{t.applicable ? fmt(t.statistic, 3) : "—"}</td>
              <td className="num text-right">{t.applicable ? fmtP(t.p_value) : "—"}</td>
              <td className="num text-right">{t.applicable && t.p_holm !== undefined ? fmtP(t.p_holm) : "—"}</td>
              <td className="min-w-[220px] text-[12.5px]">{sigText(t)}<div className="mt-0.5 text-[11.5px] leading-snug text-muted">{t.interpretation ?? t.note}</div></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PerRowTests({ e }: { e: Experiment }) {
  const s = e.result!.statistics.per_row;
  const isCls = e.task_type === "classification";
  return (
    <Card title={isCls ? "McNemar's test on paired predictions" : "Wilcoxon signed-rank test on paired errors"} subtitle={s.description}>
      <TestTable tests={s.tests} kind={isCls ? "mcnemar" : "wilcoxon"} />
      {isCls && (
        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          {s.tests.map((t, i) => {
            const keys = Object.keys(t).filter((k) => k.startsWith("only_"));
            return (
              <div key={i} className="rounded-lg border border-line-2 bg-paper/50 p-3 text-[12px]">
                <div className="mb-1.5 font-semibold text-ink">{t.comparison}</div>
                <div className="grid grid-cols-2 gap-1 text-ink-2">
                  <span>both correct</span><span className="num text-right">{t.both_correct}</span>
                  {keys.map((k) => <Fragment key={k}><span>{k.replace("only_", "only ").replace("_correct", " correct")}</span><span className="num text-right">{String(t[k])}</span></Fragment>)}
                  <span>both wrong</span><span className="num text-right">{t.both_wrong}</span>
                </div>
              </div>
            );
          })}
        </div>
      )}
      <Notice className="mt-4">{s.caveat}</Notice>
    </Card>
  );
}

function AcrossRuns({ e }: { e: Experiment }) {
  const a = e.result!.statistics.across_runs;
  return (
    <Card title="Across repeated runs" subtitle={`${a.tests[0]?.test ?? "Test"} on the per-run ${a.metric.toUpperCase()} values (${a.n_runs} run${a.n_runs > 1 ? "s" : ""})`}>
      {a.tests.length ? <TestTable tests={a.tests} kind="runs" /> : <p className="text-sm text-muted">No across-run tests were possible.</p>}
      {a.note && <Notice tone="warn" className="mt-4">{a.note} {a.n_runs < 6 && <>Re-run with 6 or more repeats on the <Link className="underline" to={`/experiment/new?dataset=${e.dataset_id ?? ""}`}>experiment page</Link> for a meaningful test.</>}</Notice>}
    </Card>
  );
}

function ShapSection({ e }: { e: Experiment }) {
  const sh = e.result!.shap;
  const [cond, setCond] = useState<Condition>("baseline");
  const [topN, setTopN] = useState(12);
  const conds = sh.conditions ?? ({} as Record<Condition, never>);
  const usable = CONDITIONS.filter((c) => conds[c] && !conds[c].skipped);
  const features = useMemo(() => {
    const base = usable.length ? conds[usable[0]] : null;
    if (!base?.mean_abs_shap) return [];
    const score: Record<string, number> = {};
    for (const c of usable) for (const [f, v] of Object.entries(conds[c].mean_abs_shap ?? {})) score[f] = Math.max(score[f] ?? 0, v);
    return Object.entries(score).sort((x, y) => y[1] - x[1]).slice(0, topN).map(([f]) => f);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sh, topN]);

  if (!sh.enabled) {
    return <Card title="SHAP explainability"><Notice tone="warn">{sh.skipped_reason ?? "SHAP was switched off for this experiment."}</Notice></Card>;
  }
  const cur = conds[cond];
  return (
    <Card title="SHAP explainability" subtitle={`${sh.rows_explained} test rows explained (${sh.row_selection})`}
      actions={<select className="input w-auto py-1 text-[12.5px]" value={topN} onChange={(ev) => setTopN(Number(ev.target.value))} aria-label="Number of features">{[8, 12, 20, 40].map((n) => <option key={n} value={n}>Top {n}</option>)}</select>}>
      <div className="space-y-6">
        {sh.rows_note && <Notice tone="warn">{sh.rows_note}</Notice>}
        <div className="overflow-x-auto">
          <table className="table-clean">
            <thead><tr><th>Condition</th><th>Method</th><th>Output explained</th><th className="text-right">Additivity error <Tip text="Largest |f(x) − (base value + Σ SHAP)| over the explained rows. Exact methods reach floating-point precision." /></th></tr></thead>
            <tbody>
              {CONDITIONS.map((c) => (
                <tr key={c}>
                  <td><span className="inline-flex items-center gap-1.5"><ConditionDot c={c} />{CONDITION_LABEL[c]}</span></td>
                  {conds[c]?.skipped ? <td colSpan={3} className="text-[12.5px] text-muted">{conds[c].reason}</td> : (
                    <>
                      <td className="text-[12.5px]">{conds[c]?.method}{conds[c]?.exact === false && <span className="chip ml-1.5">approximate</span>}<div className="text-[11px] text-muted">{conds[c]?.implementation}</div></td>
                      <td className="text-[12.5px]">{conds[c]?.output_space}{conds[c]?.aggregation && <div className="text-[11px] text-muted">{conds[c]?.aggregation}</div>}</td>
                      <td className="num text-right">{conds[c]?.additivity_max_error !== null && conds[c]?.additivity_max_error !== undefined ? conds[c]!.additivity_max_error!.toExponential(1) : "—"}</td>
                    </>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {features.length > 0 && (
          <div>
            <div className="mb-2 text-[13px] font-semibold text-ink">Mean |SHAP| per feature, by condition</div>
            <ShapCompare features={features} values={Object.fromEntries(usable.map((c) => [c, conds[c].mean_abs_shap!]))} />
          </div>
        )}
        {usable.length > 0 && (
          <div>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
              <div className="text-[13px] font-semibold text-ink">Beeswarm: how each feature pushes individual predictions</div>
              <Tabs value={cond} onChange={setCond} options={usable.map((c) => ({ value: c, label: CONDITION_LABEL[c] }))} />
            </div>
            {cur && !cur.skipped && cur.beeswarm ? <Beeswarm rows={cur.beeswarm.filter((b) => features.includes(b.feature)).sort((a, b) => features.indexOf(a.feature) - features.indexOf(b.feature))} /> : <p className="text-sm text-muted">No per-row values for this condition.</p>}
          </div>
        )}
        <div className="space-y-1 text-[12px] text-muted">{(sh.notes ?? []).map((n, i) => <p key={i}>{n}</p>)}</div>
      </div>
    </Card>
  );
}

function Interpretation({ e }: { e: Experiment }) {
  const { meta } = useMeta();
  const r = e.result!;
  const c = r.comparison[r.primary_metric];
  const rec = recoveryText(c.recovery.status);
  const mc = r.statistics.per_row.tests;
  const find = (s: string) => mc.find((t) => t.comparison.toLowerCase().includes(s));
  const bc = find("baseline vs corrupted"), cr = find("corrupted vs remediated"), br = find("baseline vs remediated");
  const sig = (t?: StatTest) => (t?.applicable ? (t.significant ? "statistically significant" : "not statistically significant") : "not testable");
  const better = (a: number | null, b: number | null) => (a === null || b === null ? null : c.higher_is_better ? a > b : a < b);
  const lines: string[] = [];
  lines.push(`Injecting ${ISSUE_LABEL[e.issue].toLowerCase()} (${severityText(e.issue, e.severity, e.severity_value)}) into the training data changed ${c.label} from ${fmt(c.baseline)} to ${fmt(c.corrupted)} (${better(c.corrupted, c.baseline) ? "an improvement" : c.corrupted === c.baseline ? "no change" : "a loss"}; per-row difference ${sig(bc)}).`);
  lines.push(`${remediationLabel(meta, e.issue, e.remediation)} then gave ${fmt(c.remediated)}. Recovery: ${c.recovery.value !== null ? fmtPct(c.recovery.value) : "not defined"} — ${rec.label.toLowerCase()}. The corrupted vs remediated difference is ${sig(cr)}; remediated vs baseline is ${sig(br)}.`);
  if (e.repeats < 6) lines.push(`With ${e.repeats} run${e.repeats > 1 ? "s" : ""}, the across-run Wilcoxon test cannot reach significance; the per-row test above is the main evidence, and it covers one split.`);
  return (
    <Card title="Research interpretation" subtitle="Generated from this experiment's saved numbers; read it together with the tests below">
      <div className="space-y-2 font-serif text-[15.5px] leading-relaxed text-ink">{lines.map((l, i) => <p key={i}>{l}</p>)}</div>
      <p className="mt-3 text-[12px] text-muted">Model: {modelLabel(meta, e.model)}. A non-significant result means no difference was detected with this many test rows, not that the conditions are equivalent.</p>
    </Card>
  );
}
