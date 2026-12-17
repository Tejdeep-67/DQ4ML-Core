import { Eye, FlaskConical, Play } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Card, Empty, ErrorBox, Loading, Notice, PageHeader, Segmented, Spinner, Tip } from "../components/ui";
import { engine, useEngineStatus, type CorruptPreview, type Dataset, type ExperimentConfig, type Issue, type ParamSpec } from "../engine";
import { fmtInt, ISSUE_LABEL, TASK_LABEL } from "../lib/format";
import { useMeta } from "../lib/meta";
import { useAsync } from "../lib/useAsync";

type Sweep = "none" | "remediation" | "severity" | "model";

const ISSUE_HINT: Record<Issue, string> = {
  missing: "Blank out cells at random (MCAR) in the training data",
  outliers: "Push numeric values far outside their normal range",
  duplicates: "Replicate selected rows in the training data",
  mislabeled: "Flip target class labels in the training data",
  imbalance: "Undersample one class in the training data",
};

function ParamInput({ name, spec, value, onChange }: { name: string; spec: ParamSpec; value: unknown; onChange: (v: number | string | null) => void }) {
  const label = name.replace(/_/g, " ");
  if (spec.type === "choice") {
    return (
      <div>
        <label className="label capitalize">{label}{spec.help && <Tip className="ml-1" text={spec.help} />}</label>
        <select className="input" value={String(value ?? spec.default)} onChange={(e) => onChange(e.target.value)}>
          {spec.choices!.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
      </div>
    );
  }
  const isNone = spec.type === "int_or_none" && (value === null || (value === undefined && spec.default === null));
  return (
    <div>
      <label className="label capitalize">{label}{spec.help && <Tip className="ml-1" text={spec.help} />}</label>
      <div className="flex items-center gap-2">
        <input className="input num" type="number" step={spec.type === "float" ? "any" : 1} min={spec.min} max={spec.max}
          disabled={isNone} value={isNone ? "" : String(value ?? spec.default ?? "")} placeholder={isNone ? "unlimited" : undefined}
          onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} />
        {spec.type === "int_or_none" && (
          <label className="flex shrink-0 items-center gap-1 text-[12px] text-muted">
            <input type="checkbox" checked={isNone} onChange={(e) => onChange(e.target.checked ? null : (spec.min ?? 1) * 5)} /> none
          </label>
        )}
      </div>
      {spec.min !== undefined && spec.max !== undefined && <div className="mt-1 text-[11px] text-muted">{spec.min} – {spec.max}</div>}
    </div>
  );
}

export default function NewExperiment() {
  const { meta, error: metaError } = useMeta();
  const status = useEngineStatus();
  const nav = useNavigate();
  const [params, setParams] = useSearchParams();
  const datasets = useAsync(() => engine.listDatasets(), []);
  const dsId = params.get("dataset") ?? "";
  const dsFull = useAsync<Dataset | null>(() => (dsId ? engine.getDataset(dsId) : Promise.resolve(null)), [dsId]);
  const ds = dsFull.data;
  const task = ds?.task_type ?? null;

  const [issue, setIssue] = useState<Issue>("missing");
  const [severity, setSeverity] = useState("medium");
  const [customValue, setCustomValue] = useState<number>(0.15);
  const [strategy, setStrategy] = useState<"random" | "columnwise">("random");
  const [outMethod, setOutMethod] = useState<"extreme" | "iqr">("extreme");
  const [magnitude, setMagnitude] = useState<number>(5);
  const [minority, setMinority] = useState<string>("");
  const [columns, setColumns] = useState<string[]>([]);
  const [remMethod, setRemMethod] = useState("");
  const [remParams, setRemParams] = useState<Record<string, number>>({});
  const [model, setModel] = useState("");
  const [modelParams, setModelParams] = useState<Record<string, number | string | null>>({});
  const [testSize, setTestSize] = useState(0.2);
  const [seed, setSeed] = useState(42);
  const [repeats, setRepeats] = useState(7);
  const [primary, setPrimary] = useState("");
  const [positive, setPositive] = useState("");
  const [shapOn, setShapOn] = useState(true);
  const [shapRows, setShapRows] = useState(100);
  const [label, setLabel] = useState("");
  const [sweep, setSweep] = useState<Sweep>("none");

  const [preview, setPreview] = useState<CorruptPreview | null>(null);
  const [busy, setBusy] = useState<"preview" | "run" | null>(null);
  const [progress, setProgress] = useState<string[]>([]);
  const [err, setErr] = useState<Error | null>(null);

  const features = useMemo(() => (ds?.schema ?? []).filter((c) => c.role === "feature" && !c.is_target), [ds]);
  const numeric = features.filter((c) => c.type === "numeric");
  const classes = ds?.target_analysis?.classes ?? [];

  // keep choices valid when the dataset / issue changes
  useEffect(() => {
    if (!meta || !task) return;
    if (task === "regression" && issue === "imbalance") setIssue("missing");
    const models = Object.entries(meta.models).filter(([, m]) => m.task === task);
    if (!models.find(([k]) => k === model)) { setModel(models[0][0]); setModelParams({}); }
    if (!primary || !(primary in meta.metrics[task])) setPrimary(task === "classification" ? "f1" : "rmse");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta, task, ds?.id]);
  useEffect(() => {
    if (!meta) return;
    const opts = Object.keys(meta.remediation[issue]);
    if (!opts.includes(remMethod)) { setRemMethod(opts[0]); setRemParams({}); }
    setColumns([]);
    setPreview(null);
    if (issue === "outliers") setMagnitude(outMethod === "extreme" ? 5 : 3);
    if (issue === "imbalance") setCustomValue(5); else setCustomValue(0.15);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta, issue]);
  useEffect(() => { setPreview(null); setErr(null); }, [ds?.id]);

  if (metaError) return <ErrorBox error={metaError} title="The engine did not start" />;
  if (!meta) return <Loading text={status.phase === "loading" ? "Waiting for the Python engine" : "Loading"} />;

  const ready = (datasets.data ?? []).filter((d) => d.target);
  const presets = meta.severity_presets[issue];
  const severityValue = severity === "custom" ? customValue : presets[severity];

  const config = (): ExperimentConfig => ({
    dataset_id: ds!.id,
    target: ds!.target!,
    task_type: ds!.task_type!,
    issue,
    corruption: {
      mode: "inject",
      severity,
      value: severity === "custom" ? customValue : null,
      columns: issue !== "imbalance" && columns.length ? columns : null,
      ...(issue === "missing" ? { strategy } : {}),
      ...(issue === "outliers" ? { method: outMethod, magnitude } : {}),
      ...(issue === "imbalance" ? { minority_class: minority || null } : {}),
    },
    remediation: { method: remMethod, params: remParams },
    model: { name: model, params: modelParams },
    split: { test_size: testSize, seed },
    repeats,
    primary_metric: primary,
    positive_label: task === "classification" && positive ? positive : null,
    explain: { enabled: shapOn, rows: shapRows, kernel_samples: 512 },
    label: label.trim() || null,
  });

  const doPreview = async () => {
    setBusy("preview"); setErr(null);
    try { setPreview(await engine.corruptPreview(config())); } catch (e) { setErr(e as Error); setPreview(null); } finally { setBusy(null); }
  };

  const variants = (): { cfg: ExperimentConfig; name: string }[] => {
    const base = config();
    if (sweep === "remediation") return Object.entries(meta.remediation[issue]).map(([k, r]) => ({ name: r.label, cfg: { ...base, remediation: { method: k, params: k === remMethod ? remParams : {} } } }));
    if (sweep === "severity") return Object.keys(presets).map((s) => ({ name: `${s} severity`, cfg: { ...base, corruption: { ...base.corruption, severity: s, value: null } } }));
    if (sweep === "model") return Object.entries(meta.models).filter(([, m]) => m.task === task).map(([k, m]) => ({ name: m.label, cfg: { ...base, model: { name: k, params: k === model ? modelParams : {} } } }));
    return [{ name: "experiment", cfg: base }];
  };

  const run = async () => {
    setBusy("run"); setErr(null); setProgress([]);
    const list = variants();
    const study = list.length > 1 ? `study-${Date.now().toString(36)}` : null;
    const ids: string[] = [];
    try {
      await engine.validate(list[0].cfg);
      for (const [i, v] of list.entries()) {
        const prefix = list.length > 1 ? `[${i + 1}/${list.length}] ${v.name}: ` : "";
        setProgress((p) => [...p, `${prefix}started`]);
        const exp = await engine.run({ ...v.cfg, study_id: study }, (_stage, message) => setProgress((p) => [...p, prefix + message]));
        ids.push(exp.id);
        if (exp.status === "failed") throw Object.assign(new Error(exp.error ?? "The experiment failed."), { expId: exp.id });
        setProgress((p) => [...p, `${prefix}saved`]);
      }
      nav(ids.length > 1 ? `/compare?ids=${ids.join(",")}` : `/experiments/${ids[0]}`);
    } catch (e) {
      setErr(e as Error);
    } finally {
      setBusy(null);
    }
  };

  const remSpec = meta.remediation[issue][remMethod];
  const modelSpec = meta.models[model];
  const colChoices = issue === "outliers" ? numeric : features;

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Step 2" title="Configure an experiment">
        Choose the data quality issue to inject, how severe it is, how to remediate it and which model to train. The same
        split, model and seed are used for the baseline, corrupted and remediated conditions.
      </PageHeader>

      <Card title="Dataset">
        {datasets.loading && !datasets.data ? <Loading /> : ready.length === 0 ? (
          <Empty title="No dataset with a target yet" action={<Link to="/datasets" className="btn-primary">Go to datasets</Link>}>Upload or load a dataset and confirm its target column first.</Empty>
        ) : (
          <div className="grid gap-4 md:grid-cols-[1fr_auto] md:items-end">
            <div>
              <label className="label" htmlFor="ds">Dataset</label>
              <select id="ds" className="input" value={dsId} onChange={(e) => setParams(e.target.value ? { dataset: e.target.value } : {})}>
                <option value="">Choose a dataset…</option>
                {ready.map((d) => <option key={d.id} value={d.id}>{d.name} — target {d.target} ({d.task_type})</option>)}
              </select>
            </div>
            {ds && <div className="text-[13px] text-muted md:pb-2">{fmtInt(ds.rows)} rows · {features.length} features · {TASK_LABEL[ds.task_type!]} · <Link className="text-accent hover:underline" to={`/datasets/${ds.id}`}>profile</Link></div>}
          </div>
        )}
        {ds && ds.target_analysis && !ds.target_analysis.valid && <Notice tone="warn" className="mt-3">{ds.target_analysis.messages.join(" ")}</Notice>}
      </Card>

      {ds && task && (
        <>
          <Card title="1 · Data quality issue">
            <Segmented name="Issue" value={issue} onChange={setIssue} options={(["missing", "imbalance", "outliers"] as Issue[]).map((k) => ({
              value: k, label: ISSUE_LABEL[k],
              hint: k === "imbalance" && task === "regression" ? "Classification only" : k === "outliers" && numeric.length === 0 ? "Needs numeric features" : ISSUE_HINT[k],
              disabled: (k === "imbalance" && task === "regression") || (k === "outliers" && numeric.length === 0),
            }))} />
          </Card>

          <Card title="2 · Corruption severity" subtitle={issue === "imbalance" ? "Target majority : minority ratio in the corrupted training data" : issue === "missing" ? "Share of training cells (in the selected columns) set to missing" : "Share of training rows whose values are pushed out of range"}>
            <div className="space-y-5">
              <Segmented name="Severity" value={severity} onChange={setSeverity} options={[
                ...Object.entries(presets).map(([k, v]) => ({ value: k, label: k[0].toUpperCase() + k.slice(1), hint: issue === "imbalance" ? `${v}:1` : `${v * 100}%` })),
                { value: "custom", label: "Custom", hint: "Set your own" },
              ]} />
              {severity === "custom" && (
                <div className="max-w-xs">
                  <label className="label">{issue === "imbalance" ? "Ratio (majority : minority)" : "Rate (0 – 1)"}</label>
                  <input className="input num" type="number" step={issue === "imbalance" ? 0.5 : 0.01} min={issue === "imbalance" ? 1 : 0.01} max={issue === "imbalance" ? 100 : 0.9} value={customValue} onChange={(e) => setCustomValue(Number(e.target.value))} />
                </div>
              )}
              <div className="grid gap-4 md:grid-cols-2">
                {issue === "missing" && (
                  <div>
                    <label className="label">Pattern <Tip text="Random: cells chosen uniformly across the selected columns. Column-wise: the same rate in every selected column." /></label>
                    <select className="input" value={strategy} onChange={(e) => setStrategy(e.target.value as "random" | "columnwise")}>
                      <option value="random">Random cells (MCAR)</option><option value="columnwise">Same rate per column (MCAR)</option>
                    </select>
                  </div>
                )}
                {issue === "outliers" && (
                  <>
                    <div>
                      <label className="label">Injection method</label>
                      <select className="input" value={outMethod} onChange={(e) => { const m = e.target.value as "extreme" | "iqr"; setOutMethod(m); setMagnitude(m === "extreme" ? 5 : 3); }}>
                        {Object.entries(meta.outlier_methods).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                      </select>
                    </div>
                    <div>
                      <label className="label">Magnitude ({outMethod === "extreme" ? "× standard deviation" : "× IQR beyond the quartile"})</label>
                      <input className="input num" type="number" step={0.5} min={0.5} max={100} value={magnitude} onChange={(e) => setMagnitude(Number(e.target.value))} />
                    </div>
                  </>
                )}
                {issue === "imbalance" && (
                  <div>
                    <label className="label">Class to reduce <Tip text="This class is undersampled in the training partition until the ratio is reached. The test partition keeps its natural balance." /></label>
                    <select className="input" value={minority} onChange={(e) => setMinority(e.target.value)}>
                      <option value="">Smallest class (default)</option>
                      {classes.map((c) => <option key={c.label} value={c.label}>{c.label} ({fmtInt(c.count)})</option>)}
                    </select>
                  </div>
                )}
              </div>
              {issue !== "imbalance" && (
                <details className="group">
                  <summary className="cursor-pointer text-[13px] font-medium text-accent">Columns to corrupt: {columns.length ? `${columns.length} selected` : `all ${colChoices.length} ${issue === "outliers" ? "numeric " : ""}features`}</summary>
                  <div className="mt-3 flex max-h-56 flex-wrap gap-1.5 overflow-auto">
                    {colChoices.map((c) => {
                      const on = columns.includes(c.name);
                      return <button key={c.name} type="button" onClick={() => setColumns((cs) => on ? cs.filter((x) => x !== c.name) : [...cs, c.name])}
                        className={`rounded-full border px-2.5 py-1 text-[12px] ${on ? "border-navy bg-navy text-white" : "border-line bg-surface text-ink-2 hover:border-ink-2/30"}`}>{c.name}</button>;
                    })}
                  </div>
                  {columns.length > 0 && <button className="mt-2 text-[12px] text-muted underline" onClick={() => setColumns([])}>Use all columns</button>}
                </details>
              )}
            </div>
          </Card>

          <Card title="3 · Remediation technique" subtitle="Fitted on the corrupted training partition only; the test partition is never touched.">
            <Segmented name="Remediation" value={remMethod} onChange={(v) => { setRemMethod(v); setRemParams({}); setPreview(null); }} options={Object.entries(meta.remediation[issue]).map(([k, r]) => ({ value: k, label: r.label }))} />
            {remSpec && <p className="mt-3 text-[13px] leading-relaxed text-ink-2">{remSpec.description}</p>}
            {remSpec?.params && (
              <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {Object.entries(remSpec.params).map(([k, spec]) => <ParamInput key={k} name={k} spec={spec} value={remParams[k]} onChange={(v) => setRemParams((p) => ({ ...p, [k]: v as number }))} />)}
              </div>
            )}
          </Card>

          <Card title="4 · Machine learning model" subtitle="Identical hyperparameters and random seed in all three conditions.">
            <Segmented name="Model" value={model} onChange={(v) => { setModel(v); setModelParams({}); }} options={Object.entries(meta.models).filter(([, m]) => m.task === task).map(([k, m]) => ({ value: k, label: m.label, hint: m.family === "tree" ? "tree-based" : m.family === "linear" ? "linear" : "distance / kernel" }))} />
            {modelSpec && Object.keys(modelSpec.params).length > 0 && (
              <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {Object.entries(modelSpec.params).map(([k, spec]) => <ParamInput key={k} name={k} spec={spec} value={modelParams[k]} onChange={(v) => setModelParams((p) => ({ ...p, [k]: v }))} />)}
              </div>
            )}
          </Card>

          <Card title="5 · Experiment settings">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="label">Test size <Tip text="Share of rows held out as the clean test partition (identical for all conditions)." /></label>
                <select className="input" value={testSize} onChange={(e) => setTestSize(Number(e.target.value))}>
                  {[0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5].map((v) => <option key={v} value={v}>{v * 100}%</option>)}
                </select>
              </div>
              <div>
                <label className="label">Random seed</label>
                <input className="input num" type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value))))} />
              </div>
              <div>
                <label className="label">Repeats <Tip text="Independent runs with different seeds (split, corruption and model). Needed for the Wilcoxon test across runs: it needs at least 6 runs to reach p < 0.05, and about 7 to stay below 0.05 after the Holm correction over three comparisons." /></label>
                <input className="input num" type="number" min={1} max={meta.limits.max_repeats} value={repeats} onChange={(e) => setRepeats(Math.min(meta.limits.max_repeats, Math.max(1, Math.floor(Number(e.target.value)))))} />
              </div>
              <div>
                <label className="label">Primary metric</label>
                <select className="input" value={primary} onChange={(e) => setPrimary(e.target.value)}>
                  {Object.entries(meta.metrics[task]).map(([k, m]) => <option key={k} value={k}>{m.label}</option>)}
                </select>
              </div>
              {task === "classification" && classes.length === 2 && (
                <div>
                  <label className="label">Positive class <Tip text="Used for precision, recall, F1 and ROC-AUC in binary problems. Defaults to the minority class." /></label>
                  <select className="input" value={positive} onChange={(e) => setPositive(e.target.value)}>
                    <option value="">Minority class (default)</option>
                    {classes.map((c) => <option key={c.label} value={c.label}>{c.label}</option>)}
                  </select>
                </div>
              )}
              <div>
                <label className="label">SHAP explanations</label>
                <div className="flex items-center gap-2">
                  <input id="shap" type="checkbox" checked={shapOn} onChange={(e) => setShapOn(e.target.checked)} />
                  <label htmlFor="shap" className="text-[13px] text-ink-2">on</label>
                  <input className="input num" type="number" min={10} max={meta.limits.max_shap_rows} disabled={!shapOn} value={shapRows} onChange={(e) => setShapRows(Number(e.target.value))} aria-label="Rows to explain" />
                  <span className="text-[12px] text-muted">rows</span>
                </div>
              </div>
              <div className="sm:col-span-2">
                <label className="label">Label (optional)</label>
                <input className="input" maxLength={120} value={label} placeholder="e.g. Pilot run, KNN imputation k=5" onChange={(e) => setLabel(e.target.value)} />
              </div>
            </div>
            <div className="mt-5 border-t border-line-2 pt-4">
              <label className="label">Run as a study <Tip text="Runs one experiment per option with everything else fixed, then opens them side by side on the Compare page." /></label>
              <Segmented name="Sweep" value={sweep} onChange={setSweep} options={[
                { value: "none", label: "Single experiment" },
                { value: "remediation", label: "All remediation methods", hint: `${Object.keys(meta.remediation[issue]).length} runs` },
                { value: "severity", label: "All severity levels", hint: `${Object.keys(presets).length} runs` },
                { value: "model", label: "All models", hint: `${Object.values(meta.models).filter((m) => m.task === task).length} runs` },
              ]} />
            </div>
          </Card>

          <ErrorBox error={err} title="The experiment could not run" action={(err as Error & { expId?: string })?.expId ? <Link className="btn-secondary" to={`/experiments/${(err as Error & { expId?: string }).expId}`}>Open the failed record</Link> : undefined} />

          {preview && <PreviewCard p={preview} issue={issue} />}

          <div className="sticky bottom-3 z-20 flex flex-col gap-3 rounded-xl border border-line bg-surface/95 p-3 shadow-[0_8px_28px_-12px_rgba(23,32,44,0.25)] backdrop-blur sm:flex-row sm:items-center">
            <div className="min-w-0 flex-1 px-1 text-[13px] text-ink-2">
              {busy === "run" ? (
                <span className="flex items-center gap-2"><Spinner className="text-navy" /> <span className="truncate">{progress[progress.length - 1] ?? "Starting"}</span></span>
              ) : (
                <span className="line-clamp-2"><b>{ISSUE_LABEL[issue]}</b> at {severity === "custom" ? severityValue : severity} severity → <b>{remSpec?.label}</b> → <b>{modelSpec?.label}</b>, {repeats} run{repeats > 1 ? "s" : ""}{sweep !== "none" ? `, sweep over ${sweep}` : ""}</span>
              )}
            </div>
            <div className="flex gap-2">
              <button className="btn-secondary flex-1 sm:flex-none" disabled={!!busy || status.phase !== "ready"} onClick={doPreview}>{busy === "preview" ? <Spinner /> : <Eye className="h-4 w-4" />} Preview</button>
              <button className="btn-primary flex-1 sm:flex-none" disabled={!!busy || status.phase !== "ready" || !ds.target_analysis?.valid} onClick={run}>{busy === "run" ? <Spinner /> : sweep === "none" ? <Play className="h-4 w-4" /> : <FlaskConical className="h-4 w-4" />} {sweep === "none" ? "Run experiment" : "Run study"}</button>
            </div>
          </div>
          {status.phase !== "ready" && <p className="text-center text-[12.5px] text-muted">{status.message}</p>}
        </>
      )}
    </div>
  );
}

function SampleTable({ rows, title, tone }: { rows?: Record<string, unknown>[]; title: string; tone: string }) {
  if (!rows || rows.length === 0) return null;
  const cols = Object.keys(rows[0]).slice(0, 8);
  return (
    <div className="min-w-0">
      <div className="mb-1.5 text-[12px] font-semibold" style={{ color: tone }}>{title}</div>
      <div className="overflow-x-auto rounded-lg border border-line-2">
        <table className="table-clean text-[11.5px]">
          <thead><tr>{cols.map((c) => <th key={c} className="max-w-[100px] truncate">{c}</th>)}</tr></thead>
          <tbody>{rows.slice(0, 6).map((r, i) => <tr key={i}>{cols.map((c) => {
            const v = r[c];
            return <td key={c} className="num whitespace-nowrap">{v === null || v === undefined ? <span className="rounded bg-corr-soft px-1 text-corr">NA</span> : typeof v === "number" ? +v.toFixed(4) : String(v)}</td>;
          })}</tr>)}</tbody>
        </table>
      </div>
    </div>
  );
}

function PreviewCard({ p, issue }: { p: CorruptPreview; issue: Issue }) {
  const c = p.corruption as Record<string, unknown>;
  const r = (p.remediation ?? {}) as Record<string, unknown>;
  const facts: string[] = [];
  if (issue === "missing") facts.push(`${fmtInt(c.cells_modified as number)} of ${fmtInt(c.cells_in_selected_columns as number)} training cells set to missing (${((c.actual_rate as number) * 100).toFixed(1)}%)`);
  if (issue === "outliers") facts.push(`${fmtInt(c.cells_modified as number)} training cells pushed out of range (${((c.actual_rate as number) * 100).toFixed(1)}% of rows × columns), ${String(c.method)} method, magnitude ${String(c.magnitude)}`);
  if (issue === "imbalance") facts.push(`Class “${String(c.minority_class)}” undersampled: training rows ${fmtInt(c.train_rows_before as number)} → ${fmtInt(c.train_rows_after as number)}; ratio ${String(c.ratio_before)}:1 → ${String(c.achieved_ratio)}:1`);
  if (r.train_rows_after !== undefined) facts.push(`After ${String(r.label ?? "remediation")}: ${fmtInt(r.train_rows_after as number)} training rows${r.rows_added ? ` (+${fmtInt(r.rows_added as number)})` : ""}${r.rows_removed ? ` (−${fmtInt(r.rows_removed as number)})` : ""}`);
  return (
    <Card title="Preview on the first split" subtitle={`${fmtInt(p.train_rows)} training rows · ${fmtInt(p.test_rows)} clean test rows. Nothing is saved until you run the experiment.`}>
      <ul className="mb-4 space-y-1 text-[13px] text-ink-2">{facts.map((f, i) => <li key={i}>· {f}</li>)}</ul>
      {p.remediation_error && <Notice tone="warn" className="mb-4">{p.remediation_error}</Notice>}
      <div className="grid gap-4 xl:grid-cols-3">
        <SampleTable rows={p.before_sample} title="Clean training rows" tone="#3d5a8a" />
        <SampleTable rows={p.after_sample} title="After corruption" tone="#b8512e" />
        <SampleTable rows={p.remediated_sample} title="After remediation" tone="#1e7a69" />
      </div>
    </Card>
  );
}
