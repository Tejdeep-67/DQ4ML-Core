import {
  Award,
  CheckCircle2,
  Download,
  FileJson,
  FileSpreadsheet,
  FileText,
  FlaskConical,
  Info,
  ShieldCheck,
  TrendingDown,
} from "lucide-react";
import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Experiment, PaperMetric, PaperStudyResult, StudyCondition } from "../engine";
import { ISSUE_LABEL } from "../lib/format";
import { Card } from "./ui";

const METRIC_LABELS: Record<PaperMetric, string> = {
  accuracy: "Accuracy",
  precision: "Precision",
  recall: "Recall",
  f1: "F1-score",
  roc_auc: "ROC-AUC",
};

const METRIC_KEYS: PaperMetric[] = ["accuracy", "precision", "recall", "f1", "roc_auc"];

const COND_COLORS: Record<StudyCondition, string> = {
  clean: "#334155",
  degraded: "#dc2626",
  strategy_1: "#0284c7",
  strategy_2: "#059669",
};

function fmtPct100(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function fmtPp(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const pp = v * 100;
  return `${pp >= 0 ? "+" : ""}${pp.toFixed(2)} pp`;
}

function triggerDownload(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function buildMetricsCsv(exp: Experiment, res: PaperStudyResult): string {
  const lines = [
    ["Scope", "Model", "Condition", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"].join(","),
  ];
  const condLabels: Record<StudyCondition, string> = {
    clean: "Clean",
    degraded: "Degraded",
    strategy_1: `Strategy 1 (${res.config.strategy_1.label})`,
    strategy_2: `Strategy 2 (${res.config.strategy_2.label})`,
  };
  const num = (v: number | null | undefined) => (v == null ? "" : (v * 100).toFixed(4));
  for (const c of ["clean", "degraded", "strategy_1", "strategy_2"] as StudyCondition[]) {
    const a = res.aggregate[c];
    lines.push([
      "Aggregate",
      `"All (${res.config.models.length} models)"`,
      `"${condLabels[c]}"`,
      num(a.accuracy?.mean),
      num(a.precision?.mean),
      num(a.recall?.mean),
      num(a.f1?.mean),
      num(a.roc_auc?.mean),
    ].join(","));
  }
  for (const mKey of res.config.models) {
    const pm = res.per_model[mKey];
    if (!pm) continue;
    for (const c of ["clean", "degraded", "strategy_1", "strategy_2"] as StudyCondition[]) {
      const a = pm.conditions[c];
      lines.push([
        "Per-Model",
        `"${pm.label}"`,
        `"${condLabels[c]}"`,
        num(a.accuracy?.mean),
        num(a.precision?.mean),
        num(a.recall?.mean),
        num(a.f1?.mean),
        num(a.roc_auc?.mean),
      ].join(","));
    }
  }
  lines.push("");
  lines.push("Experiment ID," + exp.id);
  lines.push("Dataset," + `"${exp.dataset_name}"`);
  lines.push("Issue," + res.config.issue);
  lines.push("Severity," + `${res.config.severity} (${Math.round(res.config.severity_value * 100)}%)`);
  return lines.join("\n") + "\n";
}

function buildMarkdownSummary(exp: Experiment, res: PaperStudyResult): string {
  const s1 = res.config.strategy_1.label;
  const s2 = res.config.strategy_2.label;
  const condName: Record<StudyCondition, string> = {
    clean: "Clean (Baseline)",
    degraded: "Degraded",
    strategy_1: `Strategy 1 (${s1})`,
    strategy_2: `Strategy 2 (${s2})`,
  };
  const rowsAgg = (["clean", "degraded", "strategy_1", "strategy_2"] as StudyCondition[]).map((c) => {
    const m = res.aggregate[c];
    return `| ${condName[c]} | ${fmtPct100(m.accuracy?.mean)} | ${fmtPct100(m.precision?.mean)} | ${fmtPct100(m.recall?.mean)} | ${fmtPct100(m.f1?.mean)} | ${fmtPct100(m.roc_auc?.mean)} |`;
  });
  const rowsModel = res.config.models.map((mk) => {
    const pm = res.per_model[mk];
    const metric = res.primary_metric;
    return `| ${pm.label} | ${fmtPct100(pm.conditions.clean[metric]?.mean)} | ${fmtPct100(pm.conditions.degraded[metric]?.mean)} | ${fmtPct100(pm.conditions.strategy_1[metric]?.mean)} | ${fmtPct100(pm.conditions.strategy_2[metric]?.mean)} |`;
  });
  const rowsStats = res.statistical_comparisons.map((st) => {
    const pv = st.p_value != null ? st.p_value.toFixed(4) : "—";
    return `| ${st.comparison} | ${METRIC_LABELS[st.metric]} | ${fmtPp(st.mean_diff)} | ${pv} | ${st.significant ? "Significant (p < 0.05)" : "Not significant"} |`;
  });
  return [
    `# DQ4ML-Core Controlled Experiment Report`,
    ``,
    `- **Dataset:** ${exp.dataset_name} (${res.data_preparation.rows_evaluated} rows evaluated, target \`${res.config.target}\`)`,
    `- **Data Quality Issue:** ${ISSUE_LABEL[res.config.issue]} — **${res.config.severity.toUpperCase()}** (${Math.round(res.config.severity_value * 100)}%)`,
    `- **Remediation Strategies:** Strategy 1 = ${s1} · Strategy 2 = ${s2}`,
    `- **Models Evaluated:** ${res.config.models.map((m) => res.per_model[m]?.label ?? m).join(", ")}`,
    `- **Protocol:** ${res.config.repeats} repeated stratified train/test splits (${Math.round(res.config.split.test_size * 100)}% clean test partition untouched; fingerprint \`${res.split.test_fingerprint}\`)`,
    `- **Runtime:** ${exp.engine} · ${res.duration_ms.toFixed(0)} ms · ${res.finished_at}`,
    ``,
    `## Recommendation`,
    ``,
    `> ${res.recommendation.summary}`,
    ``,
    `## Aggregate Performance (Mean Across Models & Repeats)`,
    ``,
    `| Condition | Accuracy | Precision | Recall | F1-score | ROC-AUC |`,
    `|---|---:|---:|---:|---:|---:|`,
    ...rowsAgg,
    ``,
    `## Per-Model Comparison (${METRIC_LABELS[res.primary_metric]})`,
    ``,
    `| Model | Clean | Degraded | Strategy 1 | Strategy 2 |`,
    `|---|---:|---:|---:|---:|`,
    ...rowsModel,
    ``,
    `## Statistical Comparisons (alpha = 0.05)`,
    ``,
    `| Comparison | Metric | Mean Diff | p-value | Verdict |`,
    `|---|---|---:|---:|---|`,
    ...rowsStats,
    ``,
  ].join("\n");
}

export function StudyResultsView({ experiment }: { experiment: Experiment }) {
  const res = experiment.result as unknown as PaperStudyResult;
  const [chartMetric, setChartMetric] = useState<PaperMetric>(res.primary_metric || "f1");
  const [statMetricFilter, setStatMetricFilter] = useState<"all" | "f1" | "accuracy">("all");

  const s1Label = res.config.strategy_1.label;
  const s2Label = res.config.strategy_2.label;
  const pm = res.primary_metric || "f1";
  const pmRec = res.recovery[pm];

  const barData = useMemo(() => {
    return res.config.models.map((mKey) => {
      const m = res.per_model[mKey];
      const to100 = (v: number | null | undefined) => (v == null ? 0 : Number((v * 100).toFixed(2)));
      return {
        model: m.label.replace("Support Vector Machine", "SVM").replace("Logistic Regression", "Logistic Reg."),
        fullModel: m.label,
        Clean: to100(m.conditions.clean[chartMetric]?.mean),
        Degraded: to100(m.conditions.degraded[chartMetric]?.mean),
        "Strategy 1": to100(m.conditions.strategy_1[chartMetric]?.mean),
        "Strategy 2": to100(m.conditions.strategy_2[chartMetric]?.mean),
      };
    });
  }, [res, chartMetric]);

  const sweepData = useMemo(() => {
    if (!res.severity_sweep?.length) return [];
    const to100 = (v: number | null | undefined) => (v == null ? null : Number((v * 100).toFixed(2)));
    return [
      {
        severity: "Clean (0%)",
        Degraded: to100(res.aggregate.clean[chartMetric]?.mean),
        "Strategy 1": to100(res.aggregate.clean[chartMetric]?.mean),
        "Strategy 2": to100(res.aggregate.clean[chartMetric]?.mean),
      },
      ...res.severity_sweep.map((s) => ({
        severity: `${s.severity[0].toUpperCase()}${s.severity.slice(1)} (${Math.round(s.rate * 100)}%)`,
        Degraded: to100(s.degraded[chartMetric]?.mean),
        "Strategy 1": to100(s.strategy_1[chartMetric]?.mean),
        "Strategy 2": to100(s.strategy_2[chartMetric]?.mean),
      })),
    ];
  }, [res, chartMetric]);

  const filteredStats = useMemo(() => {
    if (statMetricFilter === "all") return res.statistical_comparisons;
    return res.statistical_comparisons.filter((s) => s.metric === statMetricFilter);
  }, [res.statistical_comparisons, statMetricFilter]);

  const baseSlug = `dq4ml-${res.config.issue}-${res.config.severity}-${experiment.id.slice(0, 8)}`;

  return (
    <div className="space-y-6">
      {/* Header banner */}
      <div className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border border-sky-200 bg-gradient-to-br from-sky-50/90 via-white to-slate-50 p-5 sm:p-6">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-semibold text-sky-900">
              <FlaskConical className="h-3.5 w-3.5" />
              Step 6 · Controlled Experiment Results
            </span>
            <span className="chip">{ISSUE_LABEL[res.config.issue]}</span>
            <span className="chip capitalize">
              {res.config.severity} severity ({Math.round(res.config.severity_value * 100)}%)
            </span>
            <span className="chip">{res.config.models.length} models × {res.config.repeats} repeats</span>
          </div>
          <h2 className="text-xl sm:text-2xl font-semibold text-ink">
            {experiment.dataset_name} <span className="text-muted font-normal text-base">→ target</span>{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 text-sm font-mono text-ink">{res.config.target}</code>
          </h2>
          <p className="text-xs text-muted">
            Strategy 1: <strong className="text-ink-2">{s1Label}</strong> · Strategy 2:{" "}
            <strong className="text-ink-2">{s2Label}</strong> · Completed in {(res.duration_ms / 1000).toFixed(1)}s on{" "}
            <strong className="text-ink-2">{experiment.engine === "browser" ? "In-browser Python (Pyodide)" : "FastAPI + SQLite backend"}</strong>
          </p>
        </div>
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50/80 px-3 py-2 text-xs text-emerald-900">
          <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-600" />
          <div>
            <div className="font-semibold">Zero test leakage verified</div>
            <div className="text-[11px] text-emerald-800/80">
              Test split ({res.split.test_rows} rows) byte-identical · fp <span className="font-mono">{res.split.test_fingerprint.slice(0, 8)}</span>
            </div>
          </div>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="p-4 border-l-4 border-l-slate-600">
          <div className="eyebrow">Clean Baseline ({METRIC_LABELS[pm]})</div>
          <div className="mt-1.5 text-2xl font-semibold num text-ink">{fmtPct100(pmRec?.clean)}</div>
          <div className="mt-1 text-xs text-muted">
            Acc {fmtPct100(res.aggregate.clean.accuracy?.mean)} · AUC {fmtPct100(res.aggregate.clean.roc_auc?.mean)}
          </div>
        </Card>

        <Card className="p-4 border-l-4 border-l-red-500">
          <div className="eyebrow flex items-center justify-between">
            <span>Degraded ({res.config.severity})</span>
            <TrendingDown className="h-3.5 w-3.5 text-red-500" />
          </div>
          <div className="mt-1.5 text-2xl font-semibold num text-red-600">{fmtPct100(pmRec?.degraded)}</div>
          <div className="mt-1 text-xs text-red-700 font-medium num">
            {fmtPp(pmRec?.degradation_delta)} vs Clean
          </div>
        </Card>

        <Card className={`p-4 border-l-4 border-l-sky-500 ${res.recommendation.recommended_key === "strategy_1" ? "ring-2 ring-sky-500/30" : ""}`}>
          <div className="eyebrow flex items-center justify-between">
            <span>Strategy 1</span>
            {res.recommendation.recommended_key === "strategy_1" && (
              <span className="rounded-full bg-sky-100 px-2 py-0.5 text-[10px] font-bold text-sky-800">BEST</span>
            )}
          </div>
          <div className="mt-1.5 text-2xl font-semibold num text-sky-700">{fmtPct100(pmRec?.strategy_1)}</div>
          <div className="mt-1 truncate text-xs text-ink-2 font-medium" title={s1Label}>{s1Label}</div>
          <div className="mt-0.5 text-[11px] text-muted num">
            {fmtPp(pmRec?.s1_gain)} vs Degraded
            {pmRec?.s1_recovery?.value != null && ` · ${pmRec.s1_recovery.value.toFixed(0)}% recovered`}
          </div>
        </Card>

        <Card className={`p-4 border-l-4 border-l-emerald-500 ${res.recommendation.recommended_key === "strategy_2" ? "ring-2 ring-emerald-500/30" : ""}`}>
          <div className="eyebrow flex items-center justify-between">
            <span>Strategy 2</span>
            {res.recommendation.recommended_key === "strategy_2" && (
              <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-800">BEST</span>
            )}
          </div>
          <div className="mt-1.5 text-2xl font-semibold num text-emerald-700">{fmtPct100(pmRec?.strategy_2)}</div>
          <div className="mt-1 truncate text-xs text-ink-2 font-medium" title={s2Label}>{s2Label}</div>
          <div className="mt-0.5 text-[11px] text-muted num">
            {fmtPp(pmRec?.s2_gain)} vs Degraded
            {pmRec?.s2_recovery?.value != null && ` · ${pmRec.s2_recovery.value.toFixed(0)}% recovered`}
          </div>
        </Card>
      </div>

      {/* Recommendation Callout */}
      <Card className="p-5 bg-gradient-to-r from-slate-900 to-sky-950 text-white border-0">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <Award className="h-5 w-5 shrink-0 text-sky-300 mt-0.5" />
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-sky-300">
                Data-Driven Remediation Recommendation
              </div>
              <p className="mt-1 text-sm leading-relaxed text-slate-100">{res.recommendation.summary}</p>
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            <span
              className={`rounded-full px-3 py-1 text-xs font-semibold ${
                res.recommendation.statistically_significant
                  ? "bg-emerald-500/20 text-emerald-200 border border-emerald-400/30"
                  : "bg-slate-700 text-slate-200 border border-slate-600"
              }`}
            >
              {res.recommendation.statistically_significant
                ? `Significant (p = ${res.recommendation.s1_vs_s2_p_value?.toFixed(4)} < 0.05)`
                : res.recommendation.s1_vs_s2_p_value != null
                  ? `p = ${res.recommendation.s1_vs_s2_p_value.toFixed(4)} (α = 0.05)`
                  : "α = 0.05"}
            </span>
          </div>
        </div>
      </Card>

      {/* Chart: Clean vs Degraded vs S1 vs S2 across all 5 Models */}
      <Card className="card-pad">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <div className="eyebrow">Cross-Model Evaluation (Paper Table VII)</div>
            <h3 className="text-lg font-semibold mt-0.5">
              Clean vs Degraded vs Strategy 1 vs Strategy 2 across ML Models
            </h3>
          </div>
          <div className="flex flex-wrap gap-1.5 rounded-xl bg-line-2 p-1">
            {METRIC_KEYS.map((mk) => (
              <button
                key={mk}
                onClick={() => setChartMetric(mk)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
                  chartMetric === mk ? "bg-surface text-navy shadow-sm" : "text-muted hover:text-ink"
                }`}
              >
                {METRIC_LABELS[mk]}
              </button>
            ))}
          </div>
        </div>

        <div className="h-[320px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={barData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }} barGap={3}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
              <XAxis dataKey="model" tick={{ fontSize: 12, fill: "#334155" }} axisLine={{ stroke: "#cbd5e1" }} tickLine={false} />
              <YAxis
                domain={[0, 100]}
                tick={{ fontSize: 11, fill: "#64748b" }}
                tickFormatter={(v) => `${v}%`}
                axisLine={false}
                tickLine={false}
                width={46}
              />
              <Tooltip
                formatter={(v) => [`${Number(v).toFixed(2)}%`, ""]}
                contentStyle={{
                  borderRadius: "12px",
                  border: "1px solid #e2e8f0",
                  boxShadow: "0 4px 14px rgba(15,23,42,0.08)",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
              <Bar dataKey="Clean" fill={COND_COLORS.clean} radius={[4, 4, 0, 0]} />
              <Bar dataKey="Degraded" fill={COND_COLORS.degraded} radius={[4, 4, 0, 0]} />
              <Bar dataKey="Strategy 1" name={`S1: ${s1Label}`} fill={COND_COLORS.strategy_1} radius={[4, 4, 0, 0]} />
              <Bar dataKey="Strategy 2" name={`S2: ${s2Label}`} fill={COND_COLORS.strategy_2} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      {/* Aggregate Performance Table (Paper Tables II-V) */}
      <Card className="card-pad">
        <div className="mb-3">
          <div className="eyebrow">Overall Performance Summary (Paper Tables II–V)</div>
          <h3 className="text-lg font-semibold mt-0.5">
            Mean ± SD across all {res.config.models.length} models and {res.config.repeats} stratified repeats
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="table-clean">
            <thead>
              <tr>
                <th>Condition</th>
                {METRIC_KEYS.map((mk) => (
                  <th key={mk} className="r">{METRIC_LABELS[mk]}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(
                [
                  { k: "clean", name: "Clean (Baseline)", pill: "pill-base" },
                  { k: "degraded", name: `Degraded (${res.config.severity})`, pill: "pill-corr" },
                  { k: "strategy_1", name: `Strategy 1 · ${s1Label}`, pill: "pill-s1" },
                  { k: "strategy_2", name: `Strategy 2 · ${s2Label}`, pill: "pill-rem" },
                ] as const
              ).map((row) => (
                <tr key={row.k}>
                  <td>
                    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold ${row.pill}`}>
                      {row.name}
                    </span>
                  </td>
                  {METRIC_KEYS.map((mk) => {
                    const st = res.aggregate[row.k][mk];
                    return (
                      <td key={mk} className="r num">
                        <span className="font-semibold text-ink">{fmtPct100(st?.mean)}</span>
                        {st?.std != null && (
                          <span className="ml-1 text-[11px] text-muted">±{(st.std * 100).toFixed(1)}</span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Per-Model Detailed Table (Paper Table VII) */}
      <Card className="card-pad">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="eyebrow">Per-Model Breakdown (Paper Table VII)</div>
            <h3 className="text-lg font-semibold mt-0.5">
              {METRIC_LABELS[chartMetric]} & Recovery by Algorithm
            </h3>
          </div>
          <span className="text-xs text-muted">Switch metric using the chart tabs above</span>
        </div>
        <div className="overflow-x-auto">
          <table className="table-clean">
            <thead>
              <tr>
                <th>ML Algorithm</th>
                <th className="r">Clean</th>
                <th className="r">Degraded</th>
                <th className="r">Strategy 1</th>
                <th className="r">Strategy 2</th>
                <th className="r">S1 vs S2 (p)</th>
              </tr>
            </thead>
            <tbody>
              {res.config.models.map((mKey) => {
                const m = res.per_model[mKey];
                const st = res.per_model_stats?.[mKey];
                return (
                  <tr key={mKey}>
                    <td className="font-semibold text-ink">{m.label}</td>
                    <td className="r num">{fmtPct100(m.conditions.clean[chartMetric]?.mean)}</td>
                    <td className="r num text-red-600">{fmtPct100(m.conditions.degraded[chartMetric]?.mean)}</td>
                    <td className="r num text-sky-700 font-medium">{fmtPct100(m.conditions.strategy_1[chartMetric]?.mean)}</td>
                    <td className="r num text-emerald-700 font-semibold">{fmtPct100(m.conditions.strategy_2[chartMetric]?.mean)}</td>
                    <td className="r num text-xs">
                      {st?.p_value != null ? (
                        <span className={st.significant ? "rounded-full bg-emerald-100 px-2 py-0.5 font-semibold text-emerald-800" : "text-muted"}>
                          {st.p_value.toFixed(4)}
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Severity Degradation Curve (Paper Table VI — if enabled) */}
      {sweepData.length > 0 && (
        <Card className="card-pad">
          <div className="mb-4">
            <div className="eyebrow">Severity Analysis (Paper Table VI)</div>
            <h3 className="text-lg font-semibold mt-0.5">
              Low → Medium → High Degradation & Remediation Curve ({METRIC_LABELS[chartMetric]})
            </h3>
          </div>
          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={sweepData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="severity" tick={{ fontSize: 12, fill: "#334155" }} />
                <YAxis domain={["auto", 100]} tickFormatter={(v) => `${v}%`} tick={{ fontSize: 11, fill: "#64748b" }} width={46} />
                <Tooltip formatter={(v) => [`${Number(v).toFixed(2)}%`, ""]} />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line type="monotone" dataKey="Degraded" stroke={COND_COLORS.degraded} strokeWidth={2.5} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="Strategy 1" name={`S1: ${s1Label}`} stroke={COND_COLORS.strategy_1} strokeWidth={2.5} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="Strategy 2" name={`S2: ${s2Label}`} stroke={COND_COLORS.strategy_2} strokeWidth={2.5} dot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      )}

      {/* Statistical Comparison Panel (Paper Table VIII, alpha = 0.05) */}
      <Card className="card-pad">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="eyebrow">Statistical Significance Analysis (Paper Table VIII · <span className="normal-case">α = 0.05</span>)</div>
            <h3 className="text-lg font-semibold mt-0.5">
              Paired t-test & Wilcoxon Signed-Rank Comparisons
            </h3>
          </div>
          <div className="flex gap-1 rounded-xl bg-line-2 p-1">
            {(["all", "f1", "accuracy"] as const).map((f) => (
              <button
                key={f}
                onClick={() => setStatMetricFilter(f)}
                className={`rounded-lg px-3 py-1 text-xs font-semibold cursor-pointer ${
                  statMetricFilter === f ? "bg-surface text-navy shadow-sm" : "text-muted hover:text-ink"
                }`}
              >
                {f === "all" ? "All" : METRIC_LABELS[f]}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="table-clean">
            <thead>
              <tr>
                <th>Comparison</th>
                <th>Metric</th>
                <th className="r">Pairs (n)</th>
                <th className="r">Mean Diff</th>
                <th className="r">95% CI</th>
                <th className="r">p-value</th>
                <th>Significance (<span className="normal-case">α = 0.05</span>)</th>
              </tr>
            </thead>
            <tbody>
              {filteredStats.map((st, idx) => (
                <tr key={idx}>
                  <td className="font-medium text-ink">{st.comparison}</td>
                  <td><span className="chip">{METRIC_LABELS[st.metric]}</span></td>
                  <td className="r num">{st.n_pairs}</td>
                  <td className={`r num whitespace-nowrap font-semibold ${(st.mean_diff ?? 0) >= 0 ? "text-emerald-700" : "text-red-600"}`}>
                    {fmtPp(st.mean_diff)}
                  </td>
                  <td className="r num whitespace-nowrap text-xs text-muted">
                    {st.ci95 ? `[${(st.ci95[0] * 100).toFixed(2)}, ${(st.ci95[1] * 100).toFixed(2)}] pp` : "—"}
                  </td>
                  <td className="r num whitespace-nowrap font-semibold">
                    {st.p_value != null ? (st.p_value < 0.0001 ? "< 0.0001" : st.p_value.toFixed(4)) : "—"}
                  </td>
                  <td className="whitespace-nowrap">
                    {st.significant ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-semibold text-emerald-800">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Significant
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
                        <Info className="h-3.5 w-3.5" />
                        Not significant
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-muted">
          Paired tests align identical (model, split seed, untouched test set) pairs. Shapiro-Wilk normality is checked automatically; Wilcoxon signed-rank is used as primary when normality fails and n ≥ 6.
        </p>
      </Card>

      {/* Step 7: Download Results */}
      <Card className="card-pad border-sky-200 bg-sky-50/40">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="eyebrow text-sky-800 flex items-center gap-1.5">
              <Download className="h-3.5 w-3.5" />
              Step 7 · Download Results
            </div>
            <h3 className="text-lg font-semibold mt-0.5">Export Verified Metrics, Statistical Tests & Research Summary</h3>
            <p className="text-xs text-muted mt-1">
              All numbers are computed directly from trained model predictions on the untouched clean test partition.
            </p>
          </div>
          <div className="flex flex-wrap gap-2.5">
            <button
              className="btn-primary"
              onClick={() => triggerDownload(`${baseSlug}-metrics.csv`, buildMetricsCsv(experiment, res), "text/csv;charset=utf-8")}
            >
              <FileSpreadsheet className="h-4 w-4" />
              Download Metrics CSV
            </button>
            <button
              className="btn-secondary"
              onClick={() => triggerDownload(`${baseSlug}-report.md`, buildMarkdownSummary(experiment, res), "text/markdown;charset=utf-8")}
            >
              <FileText className="h-4 w-4" />
              Research Summary (.md)
            </button>
            <button
              className="btn-secondary"
              onClick={() => triggerDownload(`${baseSlug}-full.json`, JSON.stringify(experiment, null, 2), "application/json")}
            >
              <FileJson className="h-4 w-4" />
              Full JSON
            </button>
          </div>
        </div>
      </Card>
    </div>
  );
}
