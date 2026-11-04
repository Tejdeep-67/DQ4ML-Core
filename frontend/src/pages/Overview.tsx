import { ArrowRight, Beaker, Database, FlaskConical, GitCompareArrows, History as HistoryIcon, LineChart } from "lucide-react";
import { Link } from "react-router-dom";
import { DataPlanes } from "../components/DataPlanes";
import { Card, Empty, RecoveryBadge, StatusBadge } from "../components/ui";
import { engine, useEngineStatus } from "../engine";
import { fmt, fmtDate, fmtPct, ISSUE_LABEL, modelLabel, remediationLabel } from "../lib/format";
import { useMeta } from "../lib/meta";
import { useAsync } from "../lib/useAsync";

const STEPS = [
  { n: "01", title: "Upload & profile", text: "Upload a CSV. Column types, missing values, outliers and class balance are profiled, and you confirm the target and task type." },
  { n: "02", title: "Split once", text: "A seeded, stratified train/test split is made first. The test partition stays clean and identical for every condition." },
  { n: "03", title: "Corrupt the training data", text: "Missing values (MCAR), class imbalance or outliers are injected into the training partition at a chosen severity." },
  { n: "04", title: "Remediate", text: "Imputation, resampling or outlier treatment is fitted on the corrupted training data only — never on the test rows." },
  { n: "05", title: "Train three models", text: "The same model configuration is trained on clean, corrupted and remediated data and evaluated on the same clean test rows." },
  { n: "06", title: "Measure & explain", text: "Metrics, recovery %, McNemar / Wilcoxon tests and SHAP explanations are computed from the real predictions and saved." },
];

export default function Overview() {
  const { meta } = useMeta();
  const status = useEngineStatus();
  const recent = useAsync(() => engine.history(), [status.phase === "ready"]);
  const items = (recent.data ?? []).slice(0, 5);

  return (
    <div className="space-y-12 sm:space-y-16">
      <section className="grid items-center gap-8 md:grid-cols-[1.25fr_1fr]">
        <div className="rise">
          <div className="eyebrow mb-3">Research platform · tabular machine learning</div>
          <h1 className="text-[2.1rem] leading-[1.12] font-semibold sm:text-[2.9rem]">
            How much do data quality problems cost a model — and how much can remediation win back?
          </h1>
          <p className="mt-5 max-w-xl text-[16px] leading-relaxed text-ink-2">
            DQ4ML-Core runs controlled experiments: it injects missing values, class imbalance or outliers into
            the training data at a known severity, applies a remediation technique, and compares a
            <span className="font-medium text-base"> baseline</span>, a <span className="font-medium text-corr">corrupted</span> and a
            <span className="font-medium text-rem"> remediated</span> model on the same clean test set.
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <Link to="/datasets" className="btn-primary px-5 py-2.5"><Database className="h-4 w-4" /> Upload a dataset</Link>
            <Link to="/experiment/new" className="btn-secondary px-5 py-2.5"><FlaskConical className="h-4 w-4" /> New experiment</Link>
          </div>
          <p className="mt-5 text-[12.5px] text-muted">
            No account needed. {status.kind === "browser"
              ? "In this hosted version every model is trained by a real Python engine (scikit-learn) inside your browser; your data and history stay on this device."
              : "Experiments run on the FastAPI backend and are stored in SQLite."}
          </p>
        </div>
        <DataPlanes />
      </section>

      <section>
        <div className="mb-5 flex items-end justify-between gap-4">
          <div>
            <div className="eyebrow mb-1.5">Workflow</div>
            <h2 className="text-2xl font-semibold">A leakage-safe experimental protocol</h2>
          </div>
          <Link to="/methodology" className="hidden items-center gap-1 text-sm font-medium text-accent hover:underline sm:inline-flex">Read the methodology <ArrowRight className="h-3.5 w-3.5" /></Link>
        </div>
        <ol className="grid gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-2 lg:grid-cols-3">
          {STEPS.map((s) => (
            <li key={s.n} className="bg-surface p-5">
              <div className="num text-[12px] text-muted">{s.n}</div>
              <div className="mt-1.5 font-semibold text-ink">{s.title}</div>
              <p className="mt-1.5 text-[13.5px] leading-relaxed text-ink-2">{s.text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="grid gap-6 lg:grid-cols-[1.5fr_1fr]">
        <Card title="Recent experiments" subtitle="Saved automatically after each run"
          actions={items.length > 0 ? <Link to="/history" className="text-[13px] font-medium text-accent hover:underline">View all</Link> : undefined} pad={false}>
          {recent.loading && !recent.data ? (
            <div className="p-6 text-sm text-muted">{status.phase === "loading" ? "Waiting for the engine…" : "Loading…"}</div>
          ) : items.length === 0 ? (
            <Empty icon={<Beaker className="h-5 w-5" />} title="No experiments yet" action={<Link to="/datasets" className="btn-primary">Start with a dataset</Link>}>
              Load one of the sample datasets or upload your own CSV, then configure your first experiment.
            </Empty>
          ) : (
            <ul className="divide-y divide-line-2">
              {items.map((e) => (
                <li key={e.id}>
                  <Link to={`/experiments/${e.id}`} className="flex flex-col gap-1.5 px-5 py-3.5 hover:bg-paper/60 sm:flex-row sm:items-center sm:gap-4 sm:px-6">
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-[14px] font-medium text-ink">{e.dataset_name}</div>
                      <div className="truncate text-[12.5px] text-muted">
                        {ISSUE_LABEL[e.issue]} · {remediationLabel(meta, e.issue, e.remediation)} · {modelLabel(meta, e.model)}
                      </div>
                    </div>
                    <div className="flex items-center gap-3 text-[12.5px]">
                      {e.status === "completed" ? (
                        <>
                          <span className="num text-ink-2">{e.primary_metric.toUpperCase()} {fmt(e.remediated_score, 3)}</span>
                          <RecoveryBadge status={e.recovery_status} />
                          {e.recovery_pct !== null && <span className="num w-14 text-right text-ink">{fmtPct(e.recovery_pct, 0)}</span>}
                        </>
                      ) : <StatusBadge status={e.status} />}
                    </div>
                  </Link>
                </li>
              ))}
            </ul>
          )}
          {items.length > 0 && <div className="border-t border-line-2 px-6 py-2.5 text-[11.5px] text-muted">Latest: {fmtDate(items[0].created_at)}</div>}
        </Card>
        <div className="grid gap-4">
          {[
            { to: "/datasets", icon: Database, title: "Datasets", text: "Upload, preview and profile CSV files; pick the target column." },
            { to: "/history", icon: HistoryIcon, title: "History", text: "Every run is saved with its configuration, metrics and tests." },
            { to: "/compare", icon: GitCompareArrows, title: "Compare", text: "Contrast remediation methods, models, severities and issues." },
            { to: "/methodology", icon: LineChart, title: "Methodology", text: "Recovery %, statistical tests, SHAP and known limitations." },
          ].map((q) => (
            <Link key={q.to} to={q.to} className="card group flex items-start gap-3.5 p-4 transition-colors hover:border-ink-2/25">
              <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-base-soft text-navy"><q.icon className="h-4 w-4" /></span>
              <span className="min-w-0">
                <span className="flex items-center gap-1 font-semibold text-ink">{q.title}<ArrowRight className="h-3.5 w-3.5 opacity-0 transition-opacity group-hover:opacity-100" /></span>
                <span className="mt-0.5 block text-[13px] text-muted">{q.text}</span>
              </span>
            </Link>
          ))}
        </div>
      </section>

      {meta && (
        <section className="grid gap-4 text-sm sm:grid-cols-3">
          {(["missing", "imbalance", "outliers"] as const).map((iss) => (
            <div key={iss} className="rounded-xl border border-line bg-surface/60 p-5">
              <div className="font-semibold text-ink">{ISSUE_LABEL[iss]}</div>
              <div className="mt-1 text-[12.5px] text-muted">Remediation methods</div>
              <ul className="mt-2 space-y-1 text-[13px] text-ink-2">
                {Object.entries(meta.remediation[iss]).map(([k, r]) => <li key={k}>· {r.label}</li>)}
              </ul>
            </div>
          ))}
        </section>
      )}
    </div>
  );
}
