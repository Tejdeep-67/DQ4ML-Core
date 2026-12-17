import clsx from "clsx";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Database,
  Download,
  FileUp,
  FlaskConical,
  Gauge,
  HelpCircle,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Tag,
  TrendingUp,
  Wrench,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { StudyResultsView } from "../components/StudyResultsView";
import { Card, ErrorBox, Spinner } from "../components/ui";
import {
  engine,
  useEngineStatus,
  type Dataset,
  type Experiment,
  type PaperIssue,
  type PaperMetric,
  type Sample,
} from "../engine";
import { fmtInt } from "../lib/format";
import { useMeta } from "../lib/meta";

const STEPS = [
  { n: 1, label: "Upload Dataset", short: "Dataset" },
  { n: 2, label: "Select Data Issue", short: "Issue" },
  { n: 3, label: "Select Severity", short: "Severity" },
  { n: 4, label: "Apply Remediation", short: "Remediation" },
  { n: 5, label: "Run Models", short: "Models" },
  { n: 6, label: "Compare Results", short: "Compare" },
  { n: 7, label: "Download Results", short: "Download" },
];

const ISSUE_CARDS: Array<{
  key: PaperIssue;
  title: string;
  desc: string;
  icon: typeof HelpCircle;
  s1Hint: string;
  s2Hint: string;
}> = [
  {
    key: "missing",
    title: "Missing Values",
    desc: "Removes feature entries (MCAR) in the training partition at 5%, 10%, or 20%.",
    icon: HelpCircle,
    s1Hint: "Median / Mode Imputation",
    s2Hint: "KNN Imputation",
  },
  {
    key: "outliers",
    title: "Outliers",
    desc: "Perturbs numeric training observations to extreme values (±5σ) at 5%, 10%, or 20%.",
    icon: AlertTriangle,
    s1Hint: "IQR Capping (Winsorisation)",
    s2Hint: "Isolation Forest Treatment",
  },
  {
    key: "duplicates",
    title: "Duplicate Records",
    desc: "Replicates selected training observations (exact + near-duplicates) at 5%, 10%, or 20%.",
    icon: Copy,
    s1Hint: "Exact Duplicate Removal",
    s2Hint: "Near-Duplicate Consolidation",
  },
  {
    key: "mislabeled",
    title: "Mislabeled Data",
    desc: "Flips target class labels on selected training observations at 5%, 10%, or 20%.",
    icon: Tag,
    s1Hint: "OOF Confidence Filtering",
    s2Hint: "Cross-Validated Label Correction",
  },
];

const PAPER_MODELS_META: Array<{ key: string; name: string; family: string }> = [
  { key: "logistic_regression", name: "Logistic Regression", family: "Linear" },
  { key: "decision_tree", name: "Decision Tree", family: "Tree" },
  { key: "random_forest", name: "Random Forest", family: "Bagging Ensemble" },
  { key: "svm", name: "SVM (RBF)", family: "Kernel Margin" },
  { key: "xgboost", name: "XGBoost", family: "Gradient Boosting" },
];

export default function ControlledExperiments() {
  const { meta } = useMeta();
  const engineStatus = useEngineStatus();

  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [selectedDsId, setSelectedDsId] = useState<string>("");
  const [activeDs, setActiveDs] = useState<Dataset | null>(null);
  const [target, setTarget] = useState<string>("");

  const [issue, setIssue] = useState<PaperIssue>("missing");
  const [severity, setSeverity] = useState<"low" | "medium" | "high">("medium");
  const [s1, setS1] = useState<string>("median");
  const [s2, setS2] = useState<string>("knn");
  const [models, setModels] = useState<string[]>(PAPER_MODELS_META.map((m) => m.key));
  const [repeats, setRepeats] = useState<number>(5);
  const [testSize, setTestSize] = useState<number>(0.2);
  const [seed, setSeed] = useState<number>(42);
  const [primaryMetric, setPrimaryMetric] = useState<PaperMetric>("f1");
  const [includeSweep, setIncludeSweep] = useState<boolean>(false);

  const [uploading, setUploading] = useState(false);
  const [loadingSample, setLoadingSample] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [progressMsg, setProgressMsg] = useState<string>("");
  const [err, setErr] = useState<string | null>(null);
  const [experiment, setExperiment] = useState<Experiment | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const resultsRef = useRef<HTMLDivElement | null>(null);

  // Load workspace datasets & built-in sample list when engine is ready
  useEffect(() => {
    if (engineStatus.phase !== "ready") return;
    let alive = true;
    Promise.all([engine.listDatasets(), engine.samples()])
      .then(([dsList, sampList]) => {
        if (!alive) return;
        setDatasets(dsList);
        setSamples(sampList.filter((s) => s.task_type === "classification"));
        if (dsList.length > 0 && !selectedDsId) {
          setSelectedDsId(dsList[0].id);
        }
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [engineStatus.phase]);

  // Fetch full dataset details (schema + target) when selection changes
  useEffect(() => {
    if (!selectedDsId || engineStatus.phase !== "ready") {
      setActiveDs(null);
      return;
    }
    let alive = true;
    engine
      .getDataset(selectedDsId)
      .then((d) => {
        if (!alive) return;
        setActiveDs(d);
        const candidates = (d.schema ?? []).filter((c) => c.role !== "identifier");
        const bestTarget =
          d.target ||
          candidates.find((c) => c.type === "categorical" && c.unique >= 2 && c.unique <= 20)?.name ||
          candidates[candidates.length - 1]?.name ||
          "";
        setTarget(bestTarget);
      })
      .catch((e) => {
        if (alive) setErr(e?.message ?? "Could not load dataset.");
      });
    return () => {
      alive = false;
    };
  }, [selectedDsId, engineStatus.phase]);

  // Update default Strategy 1 & Strategy 2 whenever Issue changes
  useEffect(() => {
    const pair = meta?.paper_strategies?.[issue];
    if (pair) {
      setS1(pair[0]);
      setS2(pair[1]);
    } else {
      const defaults: Record<PaperIssue, [string, string]> = {
        missing: ["median", "knn"],
        outliers: ["iqr_cap", "iso_forest"],
        duplicates: ["exact_dedup", "near_dedup"],
        mislabeled: ["conf_filter", "model_relabel"],
      };
      setS1(defaults[issue][0]);
      setS2(defaults[issue][1]);
    }
  }, [issue, meta]);

  const strategyOptions = useMemo(() => {
    const cat = meta?.remediation?.[issue] ?? {};
    return Object.entries(cat).map(([k, v]) => ({ key: k, label: v.label, description: v.description }));
  }, [meta, issue]);

  const classificationTargetCols = useMemo(() => {
    if (!activeDs?.schema) return [];
    return activeDs.schema.filter((c) => c.unique >= 2 && c.unique <= 30);
  }, [activeDs]);

  const handleUploadFile = async (file: File) => {
    setErr(null);
    setUploading(true);
    try {
      const ds = await engine.upload(file);
      const list = await engine.listDatasets();
      setDatasets(list);
      setSelectedDsId(ds.id);
      setExperiment(null);
    } catch (e: unknown) {
      setErr((e as Error)?.message ?? "CSV upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleLoadSample = async (key: string) => {
    setErr(null);
    setLoadingSample(key);
    try {
      const ds = await engine.loadSample(key);
      const list = await engine.listDatasets();
      setDatasets(list);
      setSelectedDsId(ds.id);
      setExperiment(null);
    } catch (e: unknown) {
      setErr((e as Error)?.message ?? "Could not load sample dataset.");
    } finally {
      setLoadingSample(null);
    }
  };

  const toggleModel = (key: string) => {
    setModels((prev) => {
      if (prev.includes(key)) {
        return prev.length > 1 ? prev.filter((m) => m !== key) : prev;
      }
      return [...prev, key];
    });
  };

  const handleRun = async () => {
    if (!activeDs) {
      setErr("Step 1: Upload a CSV or load a built-in dataset first.");
      return;
    }
    if (!target) {
      setErr("Step 1: Select a classification target column.");
      return;
    }
    if (s1 === s2) {
      setErr("Step 4: Strategy 1 and Strategy 2 must be different methods.");
      return;
    }
    setErr(null);
    setRunning(true);
    setProgressMsg("Splitting dataset & training models across Clean, Degraded, Strategy 1, and Strategy 2…");
    try {
      const res = await engine.runStudy(
        {
          dataset_id: activeDs.id,
          target,
          issue,
          severity,
          strategy_1: s1,
          strategy_2: s2,
          models,
          repeats,
          test_size: testSize,
          seed,
          primary_metric: primaryMetric,
          include_severity_sweep: includeSweep,
        },
        (_stage, msg) => setProgressMsg(msg),
      );
      setExperiment(res);
      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 100);
    } catch (e: unknown) {
      setErr((e as Error)?.message ?? "Experiment failed.");
    } finally {
      setRunning(false);
    }
  };

  const currentStep = experiment ? 7 : activeDs ? 5 : 1;

  return (
    <div className="space-y-6">
      {/* Compact Hero */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-5">
        <div className="max-w-3xl">
          <div className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-semibold text-sky-900">
            <FlaskConical className="h-3.5 w-3.5" />
            Controlled Data Quality Experiments · Research Paper Framework
          </div>
          <h1 className="mt-2.5 text-2xl sm:text-3xl font-semibold text-ink">
            Evaluate Data Quality Remediation on Tabular ML
          </h1>
          <p className="mt-1.5 text-sm text-ink-2">
            Inject controlled issues into the training split only, apply two remediation strategies side-by-side, train all 5 classification models, and compare Clean vs Degraded vs Strategy 1 vs Strategy 2 with paired statistical testing (α = 0.05).
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-muted">
          <ShieldCheck className="h-4 w-4 text-emerald-600" />
          <span>4 Issues · 3 Severities · 2 Strategies · 5 Models · 5 Metrics</span>
        </div>
      </div>

      {/* 7-Step Progress Rail */}
      <div className="card p-3 sm:p-4 overflow-x-auto">
        <ol className="flex items-center justify-between gap-2 min-w-[640px]">
          {STEPS.map((st, idx) => {
            const done = st.n < currentStep || (st.n === 1 && Boolean(activeDs)) || (experiment && st.n <= 7);
            const active = (st.n === 1 && !activeDs) || (st.n === 5 && Boolean(activeDs) && !experiment) || (st.n === 6 && Boolean(experiment));
            return (
              <li key={st.n} className="flex flex-1 items-center gap-2">
                <a
                  href={`#step-${st.n}`}
                  className={clsx(
                    "flex items-center gap-2 rounded-xl px-2.5 py-1.5 text-xs font-semibold transition whitespace-nowrap",
                    active ? "bg-sky-100 text-sky-900 ring-1 ring-sky-300" : done ? "text-emerald-800 hover:bg-emerald-50" : "text-muted hover:bg-line-2",
                  )}
                >
                  <span
                    className={clsx(
                      "flex h-5 w-5 items-center justify-center rounded-full text-[11px] font-bold",
                      done ? "bg-emerald-600 text-white" : active ? "bg-sky-600 text-white" : "bg-line text-muted",
                    )}
                  >
                    {done ? <Check className="h-3 w-3" /> : st.n}
                  </span>
                  <span>{st.short}</span>
                </a>
                {idx < STEPS.length - 1 && <div className="h-px flex-1 bg-line" />}
              </li>
            );
          })}
        </ol>
      </div>

      {err && <ErrorBox error={err} />}

      {/* STEP 1: Upload / Select Dataset */}
      <section id="step-1">
        <Card className="card-pad">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div className="flex items-center gap-2.5">
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-navy text-xs font-bold text-white">1</span>
              <div>
                <h2 className="text-base sm:text-lg font-semibold">Upload Dataset</h2>
                <p className="text-xs text-muted">Upload your own clean tabular CSV or start immediately with a built-in classification dataset.</p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleUploadFile(f);
                  e.target.value = "";
                }}
              />
              <button
                className="btn-primary"
                disabled={uploading || engineStatus.phase !== "ready"}
                onClick={() => fileInputRef.current?.click()}
              >
                {uploading ? <Spinner className="h-4 w-4" /> : <FileUp className="h-4 w-4" />}
                Upload CSV
              </button>
              {samples.slice(0, 2).map((s) => (
                <button
                  key={s.key}
                  className="btn-secondary"
                  disabled={Boolean(loadingSample) || engineStatus.phase !== "ready"}
                  onClick={() => handleLoadSample(s.key)}
                >
                  {loadingSample === s.key ? <Spinner className="h-4 w-4" /> : <Sparkles className="h-4 w-4 text-sky-600" />}
                  {s.name} ({fmtInt(s.rows)} rows)
                </button>
              ))}
            </div>
          </div>

          {datasets.length === 0 ? (
            <div className="rounded-xl border border-dashed border-sky-300 bg-sky-50/40 p-6 text-center">
              <Database className="mx-auto h-7 w-7 text-sky-600" />
              <div className="mt-2 text-sm font-semibold text-ink">No dataset loaded yet</div>
              <p className="mt-1 text-xs text-muted">
                Click <strong>Breast Cancer Wisconsin</strong> above for a 5-second demo, or click <strong>Upload CSV</strong> to test your own dataset.
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-12 items-end">
              <div className="md:col-span-5">
                <label className="label">Active Dataset</label>
                <select
                  className="input"
                  value={selectedDsId}
                  onChange={(e) => {
                    setSelectedDsId(e.target.value);
                    setExperiment(null);
                  }}
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({fmtInt(d.rows)} rows × {d.columns} cols)
                    </option>
                  ))}
                </select>
              </div>
              <div className="md:col-span-4">
                <label className="label">Classification Target Column</label>
                <select
                  className="input"
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                  disabled={!activeDs}
                >
                  {(classificationTargetCols.length ? classificationTargetCols : activeDs?.schema ?? []).map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} ({c.unique} classes · {c.type})
                    </option>
                  ))}
                </select>
              </div>
              <div className="md:col-span-3">
                {activeDs && (
                  <div className="rounded-xl bg-line-2 px-3.5 py-2.5 text-xs text-ink-2 flex items-center justify-between">
                    <span>
                      <strong className="num text-ink">{fmtInt(activeDs.rows)}</strong> rows ·{" "}
                      <strong className="num text-ink">{activeDs.columns}</strong> cols
                    </span>
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  </div>
                )}
              </div>
            </div>
          )}
        </Card>
      </section>

      {/* STEP 2: Select Data Issue */}
      <section id="step-2">
        <Card className="card-pad">
          <div className="flex items-center gap-2.5 mb-4">
            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-navy text-xs font-bold text-white">2</span>
            <div>
              <h2 className="text-base sm:text-lg font-semibold">Select Data Quality Issue</h2>
              <p className="text-xs text-muted">Choose one of the four tabular data quality problems evaluated in the research paper.</p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {ISSUE_CARDS.map((card) => {
              const Icon = card.icon;
              const selected = issue === card.key;
              return (
                <button
                  key={card.key}
                  type="button"
                  onClick={() => setIssue(card.key)}
                  className={clsx(
                    "text-left rounded-xl border p-4 transition-all cursor-pointer",
                    selected
                      ? "border-sky-500 bg-sky-50/70 ring-2 ring-sky-500/20"
                      : "border-line bg-surface hover:border-slate-300 hover:bg-line-2/50",
                  )}
                >
                  <div className="flex items-center justify-between">
                    <div className={clsx("rounded-lg p-2", selected ? "bg-sky-600 text-white" : "bg-line-2 text-ink-2")}>
                      <Icon className="h-4 w-4" />
                    </div>
                    {selected && <span className="rounded-full bg-sky-600 px-2 py-0.5 text-[10px] font-bold text-white">SELECTED</span>}
                  </div>
                  <div className="mt-3 text-sm font-semibold text-ink">{card.title}</div>
                  <p className="mt-1 text-xs leading-relaxed text-muted">{card.desc}</p>
                  <div className="mt-3 border-t border-line pt-2 text-[11px] text-ink-2 space-y-0.5">
                    <div><strong>S1:</strong> {card.s1Hint}</div>
                    <div><strong>S2:</strong> {card.s2Hint}</div>
                  </div>
                </button>
              );
            })}
          </div>
        </Card>
      </section>

      {/* STEP 3 & STEP 4 side by side on desktop */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* STEP 3: Select Severity */}
        <section id="step-3" className="lg:col-span-5">
          <Card className="card-pad h-full">
            <div className="flex items-center gap-2.5 mb-4">
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-navy text-xs font-bold text-white">3</span>
              <div>
                <h2 className="text-base sm:text-lg font-semibold">Select Severity</h2>
                <p className="text-xs text-muted">Degradation intensity applied to training split only.</p>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              {(
                [
                  { k: "low", label: "Low", pct: "5%", hint: "Mild" },
                  { k: "medium", label: "Medium", pct: "10%", hint: "Moderate" },
                  { k: "high", label: "High", pct: "20%", hint: "Severe" },
                ] as const
              ).map((sv) => {
                const active = severity === sv.k;
                return (
                  <button
                    key={sv.k}
                    type="button"
                    onClick={() => setSeverity(sv.k)}
                    className={clsx(
                      "rounded-xl border p-3.5 text-center transition cursor-pointer",
                      active
                        ? "border-sky-500 bg-sky-50 ring-2 ring-sky-500/20"
                        : "border-line bg-surface hover:bg-line-2/50",
                    )}
                  >
                    <Gauge className={clsx("mx-auto h-4 w-4 mb-1.5", active ? "text-sky-600" : "text-muted")} />
                    <div className="text-sm font-semibold text-ink">{sv.label}</div>
                    <div className="text-lg font-bold num text-sky-700">{sv.pct}</div>
                    <div className="text-[11px] text-muted">{sv.hint}</div>
                  </button>
                );
              })}
            </div>

            <label className="mt-4 flex items-start gap-2.5 rounded-xl border border-line bg-line-2/60 p-3 cursor-pointer">
              <input
                type="checkbox"
                checked={includeSweep}
                onChange={(e) => setIncludeSweep(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded accent-sky-600"
              />
              <span className="text-xs text-ink-2">
                <strong className="text-ink block">Include Low / Medium / High Severity Curve (Paper Table VI)</strong>
                Also evaluates all three severities to plot the degradation trajectory (takes ~2× longer).
              </span>
            </label>
          </Card>
        </section>

        {/* STEP 4: Apply Remediation (Strategy 1 vs Strategy 2) */}
        <section id="step-4" className="lg:col-span-7">
          <Card className="card-pad h-full">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div className="flex items-center gap-2.5">
                <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-navy text-xs font-bold text-white">4</span>
                <div>
                  <h2 className="text-base sm:text-lg font-semibold">Apply Remediation (Strategy 1 vs Strategy 2)</h2>
                  <p className="text-xs text-muted">Both strategies are fitted strictly on the degraded training partition.</p>
                </div>
              </div>
              <span className="chip text-emerald-800 bg-emerald-50 border-emerald-200">
                <Wrench className="h-3 w-3" /> Zero test leakage
              </span>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div className="rounded-xl border border-sky-200 bg-sky-50/40 p-4">
                <div className="text-[11px] font-bold uppercase tracking-wider text-sky-800 mb-1.5">
                  Strategy 1 · Baseline Remediation
                </div>
                <select className="input" value={s1} onChange={(e) => setS1(e.target.value)}>
                  {strategyOptions.map((o) => (
                    <option key={o.key} value={o.key}>{o.label}</option>
                  ))}
                </select>
                <p className="mt-2 text-xs leading-relaxed text-ink-2">
                  {strategyOptions.find((o) => o.key === s1)?.description}
                </p>
              </div>

              <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-4">
                <div className="text-[11px] font-bold uppercase tracking-wider text-emerald-800 mb-1.5">
                  Strategy 2 · Advanced Remediation
                </div>
                <select className="input" value={s2} onChange={(e) => setS2(e.target.value)}>
                  {strategyOptions.map((o) => (
                    <option key={o.key} value={o.key}>{o.label}</option>
                  ))}
                </select>
                <p className="mt-2 text-xs leading-relaxed text-ink-2">
                  {strategyOptions.find((o) => o.key === s2)?.description}
                </p>
              </div>
            </div>
          </Card>
        </section>
      </div>

      {/* STEP 5: Run Models */}
      <section id="step-5">
        <Card className="card-pad">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div className="flex items-center gap-2.5">
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-navy text-xs font-bold text-white">5</span>
              <div>
                <h2 className="text-base sm:text-lg font-semibold">Run Models</h2>
                <p className="text-xs text-muted">All five classification algorithms from the paper are selected by default and evaluated on identical clean test splits.</p>
              </div>
            </div>
            <button
              type="button"
              className="text-xs font-semibold text-sky-700 hover:underline cursor-pointer"
              onClick={() => setModels(PAPER_MODELS_META.map((m) => m.key))}
            >
              Select all 5 paper models
            </button>
          </div>

          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
            {PAPER_MODELS_META.map((m) => {
              const checked = models.includes(m.key);
              return (
                <button
                  key={m.key}
                  type="button"
                  onClick={() => toggleModel(m.key)}
                  className={clsx(
                    "rounded-xl border p-3 text-left transition cursor-pointer",
                    checked ? "border-sky-500 bg-sky-50/70" : "border-line bg-surface opacity-60 hover:opacity-100",
                  )}
                >
                  <div className="flex items-center justify-between">
                    <Cpu className={clsx("h-4 w-4", checked ? "text-sky-600" : "text-muted")} />
                    <span
                      className={clsx(
                        "flex h-4 w-4 items-center justify-center rounded border text-[10px]",
                        checked ? "border-sky-600 bg-sky-600 text-white" : "border-slate-300",
                      )}
                    >
                      {checked && <Check className="h-3 w-3" />}
                    </span>
                  </div>
                  <div className="mt-2 text-xs font-semibold text-ink">{m.name}</div>
                  <div className="text-[11px] text-muted">{m.family}</div>
                </button>
              );
            })}
          </div>

          {/* Protocol settings + Run button */}
          <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4 border-t border-line pt-4">
            <div>
              <label className="label flex items-center gap-1">
                <SlidersHorizontal className="h-3 w-3" /> Repeated Splits
              </label>
              <select className="input" value={repeats} onChange={(e) => setRepeats(Number(e.target.value))}>
                <option value={3}>3 repeats (fast)</option>
                <option value={5}>5 repeats (paper default)</option>
                <option value={8}>8 repeats (high power)</option>
                <option value={10}>10 repeats</option>
              </select>
            </div>
            <div>
              <label className="label">Clean Test Split</label>
              <select className="input" value={testSize} onChange={(e) => setTestSize(Number(e.target.value))}>
                <option value={0.2}>20% test / 80% train</option>
                <option value={0.25}>25% test / 75% train</option>
                <option value={0.3}>30% test / 70% train</option>
              </select>
            </div>
            <div>
              <label className="label">Primary Metric</label>
              <select className="input" value={primaryMetric} onChange={(e) => setPrimaryMetric(e.target.value as PaperMetric)}>
                <option value="f1">F1-score</option>
                <option value="accuracy">Accuracy</option>
                <option value="roc_auc">ROC-AUC</option>
                <option value="precision">Precision</option>
                <option value="recall">Recall</option>
              </select>
            </div>
            <div>
              <label className="label">Random Seed</label>
              <input
                type="number"
                className="input num"
                min={0}
                max={999999}
                value={seed}
                onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
              />
            </div>
          </div>

          <div className="mt-5 flex flex-wrap items-center justify-between gap-4">
            <div className="text-xs text-muted">
              Will train <strong className="text-ink num">{models.length * 4 * repeats}</strong> model evaluations (
              {models.length} models × 4 conditions × {repeats} stratified splits) and run paired statistical tests at α = 0.05.
            </div>
            <button
              type="button"
              className="btn-accent px-6 py-3 text-sm font-semibold"
              disabled={running || !activeDs || engineStatus.phase !== "ready"}
              onClick={handleRun}
            >
              {running ? (
                <>
                  <Spinner className="h-4 w-4 text-white" />
                  Running Experiment…
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 fill-current" />
                  Run Controlled Experiment
                </>
              )}
            </button>
          </div>

          {running && (
            <div className="mt-4 rounded-xl border border-sky-200 bg-sky-50 px-4 py-3 text-xs text-sky-900 flex items-center gap-3">
              <Spinner className="h-4 w-4 text-sky-600 shrink-0" />
              <span>{progressMsg || "Training models…"}</span>
            </div>
          )}
        </Card>
      </section>

      {/* STEPS 6 & 7: Compare Results & Download Results */}
      <div ref={resultsRef} id="step-6">
        {experiment ? (
          <div id="step-7">
            <StudyResultsView experiment={experiment} />
          </div>
        ) : (
          <Card className="p-6 border-dashed text-center text-muted">
            <div className="flex items-center justify-center gap-3 text-xs font-semibold uppercase tracking-wider text-muted">
              <span className="inline-flex items-center gap-1"><TrendingUp className="h-3.5 w-3.5" /> Step 6 · Compare Results</span>
              <span>→</span>
              <span className="inline-flex items-center gap-1"><Download className="h-3.5 w-3.5" /> Step 7 · Download Results</span>
            </div>
            <p className="mt-2 text-sm text-ink-2">
              Click <strong>Run Controlled Experiment</strong> above to generate Clean vs Degraded vs Strategy 1 vs Strategy 2 tables, charts, paired statistical tests (α = 0.05), and downloadable reports.
            </p>
          </Card>
        )}
      </div>
    </div>
  );
}
