import { ArrowRight, Check, FlaskConical } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { HBar, Histogram } from "../components/charts";
import { Card, ErrorBox, Loading, Notice, PageHeader, Spinner, Tabs, Tip } from "../components/ui";
import { engine, useEngineStatus, type ColumnSchema, type Dataset, type Profile, type TaskType } from "../engine";
import { fmt, fmtBytes, fmtDate, fmtInt, fmtPct, TASK_LABEL } from "../lib/format";
import { useAsync } from "../lib/useAsync";

type Tab = "profile" | "quality" | "preview" | "schema";

/** The backend rebuilds the schema from the inferred one plus the overrides sent, so always resend the current ones. */
function currentOverrides(ds: Dataset): Record<string, { type?: string; role?: string }> {
  const out: Record<string, { type?: string; role?: string }> = {};
  for (const c of ds.schema ?? []) {
    if (!c.overridden) continue;
    out[c.name] = {};
    if (c.type !== c.inferred_type) out[c.name].type = c.type;
    if (c.role !== c.inferred_role) out[c.name].role = c.role;
  }
  return out;
}

export default function DatasetDetail() {
  const { id = "" } = useParams();
  const status = useEngineStatus();
  const ds = useAsync(() => engine.getDataset(id), [id]);
  const [profileKey, setProfileKey] = useState(0);
  const profile = useAsync(() => engine.profile(id), [id, profileKey]);
  const [tab, setTab] = useState<Tab>("profile");

  if (ds.loading && !ds.data) return <Loading text={status.phase === "loading" ? "Waiting for the Python engine" : "Loading dataset"} />;
  if (ds.error) return <ErrorBox error={ds.error} title="Dataset not available" action={<Link to="/datasets" className="btn-secondary">Back to datasets</Link>} />;
  const d = ds.data!;

  const onSaved = (nd: Dataset) => {
    ds.setData(nd);
    setProfileKey((k) => k + 1);
  };

  return (
    <div className="space-y-6">
      <PageHeader eyebrow={<Link to="/datasets" className="hover:text-ink">← Datasets</Link>} title={d.name}
        actions={d.target && d.target_analysis?.valid ? <Link to={`/experiment/new?dataset=${d.id}`} className="btn-primary"><FlaskConical className="h-4 w-4" /> Configure experiment</Link> : undefined}>
        <span className="font-mono text-[13px]">{d.filename}</span> · {fmtInt(d.rows)} rows × {d.columns} columns · {fmtBytes(d.size_bytes)} · {d.delimiter} separated, {d.encoding} · added {fmtDate(d.created_at)}
      </PageHeader>

      <TargetPanel ds={d} onSaved={onSaved} />

      <Tabs value={tab} onChange={setTab} options={[
        { value: "profile", label: "Profile" },
        { value: "quality", label: "Data quality" },
        { value: "preview", label: "Preview" },
        { value: "schema", label: "Columns & types" },
      ]} />

      {tab === "preview" && <PreviewTab id={id} />}
      {tab === "schema" && <SchemaTab ds={d} onSaved={onSaved} />}
      {(tab === "profile" || tab === "quality") && (
        profile.loading && !profile.data ? <Loading text="Profiling" /> : profile.error ? <ErrorBox error={profile.error} /> :
          tab === "profile" ? <ProfileTab p={profile.data!} /> : <QualityTab p={profile.data!} />
      )}
    </div>
  );
}

function TargetPanel({ ds, onSaved }: { ds: Dataset; onSaved: (d: Dataset) => void }) {
  const cols = (ds.schema ?? []).filter((c) => c.role !== "identifier" || c.name === ds.target);
  const [target, setTarget] = useState(ds.target ?? "");
  const [task, setTask] = useState<TaskType | "">(ds.task_type ?? "");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<Error | null>(null);
  useEffect(() => { setTarget(ds.target ?? ""); setTask(ds.task_type ?? ""); }, [ds.target, ds.task_type]);
  const ta = ds.target_analysis;
  const dirty = target !== (ds.target ?? "") || (task || null) !== (ds.task_type ?? null);

  const save = async (t = target, k = task) => {
    if (!t) return;
    setBusy(true);
    setErr(null);
    try {
      const nd = await engine.updateSchema(ds.id, currentOverrides(ds), t, k || null);
      onSaved(nd);
      setTask(nd.task_type ?? "");
    } catch (e) {
      setErr(e as Error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card title="Target and task type" subtitle="The column the models predict. The task type is suggested from the target's values; confirm or change it.">
      <div className="grid gap-4 md:grid-cols-[1fr_1fr_auto] md:items-end">
        <div>
          <label className="label" htmlFor="target">Target column</label>
          <select id="target" className="input" value={target} onChange={(e) => { setTarget(e.target.value); setTask(""); }}>
            <option value="">Choose a column…</option>
            {cols.map((c) => <option key={c.name} value={c.name}>{c.name} ({c.type}, {fmtInt(c.unique)} unique)</option>)}
          </select>
        </div>
        <div>
          <label className="label" htmlFor="task">Task type {ta?.suggested_task && <span className="font-normal text-muted">· suggested: {TASK_LABEL[ta.suggested_task]}</span>}</label>
          <select id="task" className="input" value={task} onChange={(e) => setTask(e.target.value as TaskType)} disabled={!target}>
            <option value="">{target ? "Use the suggestion" : "—"}</option>
            <option value="classification">Classification</option>
            <option value="regression">Regression</option>
          </select>
        </div>
        <button className="btn-primary" disabled={!target || busy || (!dirty && !!ds.target)} onClick={() => save()}>
          {busy ? <Spinner /> : <Check className="h-4 w-4" />} {ds.target && !dirty ? "Saved" : "Confirm target"}
        </button>
      </div>
      <div className="mt-4 space-y-2">
        <ErrorBox error={err} title="Target not accepted" />
        {ds.target && ta && (
          ta.valid ? (
            <Notice tone="ok">
              <b>{ta.target}</b> is ready for {TASK_LABEL[ta.task_type].toLowerCase()}.
              {ta.classes && <> Classes: {ta.classes.map((c) => `${c.label} (${fmtInt(c.count)})`).join(", ")}.</>}
              {ta.target_stats && <> Range {fmt(ta.target_stats.min, 3)} – {fmt(ta.target_stats.max, 3)}, mean {fmt(ta.target_stats.mean, 3)}.</>}
              {ta.missing_target_rows > 0 && <> {fmtInt(ta.missing_target_rows)} row(s) with a missing target will be left out of experiments.</>}
              {ta.messages.length > 0 && <ul className="mt-1 list-disc pl-4">{ta.messages.map((m, i) => <li key={i}>{m}</li>)}</ul>}
              <Link to={`/experiment/new?dataset=${ds.id}`} className="ml-1 inline-flex items-center gap-1 font-medium text-rem underline-offset-2 hover:underline">Configure an experiment <ArrowRight className="h-3 w-3" /></Link>
            </Notice>
          ) : (
            <Notice tone="warn"><b>This target can't be used yet.</b><ul className="mt-1 list-disc pl-4">{ta.messages.map((m, i) => <li key={i}>{m}</li>)}</ul></Notice>
          )
        )}
      </div>
    </Card>
  );
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-lg border border-line-2 bg-paper/50 px-4 py-3">
      <div className="text-[12px] text-muted">{label}</div>
      <div className="num mt-1 text-xl text-ink">{value}</div>
      {sub && <div className="text-[11.5px] text-muted">{sub}</div>}
    </div>
  );
}

function ProfileTab({ p }: { p: Profile }) {
  const o = p.overview;
  const [showAll, setShowAll] = useState(false);
  const numeric = showAll ? p.numeric : p.numeric.slice(0, 9);
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Rows" value={fmtInt(o.rows)} sub={`${fmtInt(o.duplicate_rows)} duplicate`} />
        <Stat label="Features" value={`${o.numeric_features + o.categorical_features}`} sub={`${o.numeric_features} numeric · ${o.categorical_features} categorical`} />
        <Stat label="Missing cells" value={fmtInt(o.missing_cells)} sub={fmtPct(o.missing_cells_pct, 2)} />
        <Stat label="Excluded columns" value={`${o.excluded_columns}`} sub="identifiers / constants" />
      </div>

      {p.target && (
        <Card title={`Target · ${p.target_analysis?.target ?? ""}`} subtitle={p.target.kind === "classification" ? `Imbalance ratio ${p.target.balance.imbalance_ratio}:1 (majority ${p.target.balance.majority_class}, minority ${p.target.balance.minority_class})` : "Distribution of the regression target"}>
          {p.target.kind === "classification" ? (
            <HBar items={p.target.balance.classes.map((c) => ({ label: c.label, value: c.count, sub: `(${c.pct}%)` }))} valueFmt={fmtInt} />
          ) : p.target.numeric.histogram ? <Histogram bins={p.target.numeric.histogram} height={170} /> : null}
        </Card>
      )}

      {p.numeric.length > 0 && (
        <Card title="Numeric features" subtitle="Histograms; bars beyond the IQR fences (1.5 × IQR) are highlighted." pad={false}>
          <div className="grid gap-px bg-line-2 sm:grid-cols-2 lg:grid-cols-3">
            {numeric.map((n) => (
              <div key={n.name} className="bg-surface p-4">
                <div className="flex items-baseline justify-between gap-2">
                  <div className="truncate text-[13px] font-medium text-ink" title={n.name}>{n.name}</div>
                  {n.outliers && n.outliers.count > 0 && <span className="shrink-0 text-[11px] text-corr">{n.outliers.count} outliers</span>}
                </div>
                <div className="num mt-0.5 text-[11px] text-muted">μ {fmt(n.mean, 3)} · median {fmt(n.median, 3)} · σ {fmt(n.std, 3)}{n.missing ? ` · ${n.missing} missing` : ""}</div>
                {n.histogram && <Histogram bins={n.histogram} height={110} fences={n.outliers ? [n.outliers.lower_fence, n.outliers.upper_fence] : undefined} />}
              </div>
            ))}
          </div>
          {p.numeric.length > 9 && (
            <div className="border-t border-line-2 px-6 py-3 text-center">
              <button className="text-[13px] font-medium text-accent hover:underline" onClick={() => setShowAll((s) => !s)}>{showAll ? "Show fewer" : `Show all ${p.numeric.length} numeric features`}</button>
            </div>
          )}
        </Card>
      )}

      {p.categorical.length > 0 && (
        <Card title="Categorical features" subtitle="Most frequent categories">
          <div className="grid gap-6 md:grid-cols-2">
            {p.categorical.map((c) => (
              <div key={c.name}>
                <div className="mb-2 flex items-baseline justify-between text-[13px]"><span className="font-medium text-ink">{c.name}</span><span className="text-muted">{c.unique} categories{c.missing ? ` · ${c.missing} missing` : ""}</span></div>
                <HBar items={c.categories.slice(0, 6).map((k) => ({ label: k.value, value: k.count, sub: `(${k.pct}%)` }))} valueFmt={fmtInt} color="#5b6f95" />
                {c.other_count > 0 && <div className="mt-1 text-[11.5px] text-muted">+ {fmtInt(c.other_count)} rows in other categories</div>}
              </div>
            ))}
          </div>
        </Card>
      )}
      {p.notes.length > 0 && <div className="space-y-1 text-[12.5px] text-muted">{p.notes.map((n, i) => <p key={i}>{n}</p>)}</div>}
    </div>
  );
}

function QualityTab({ p }: { p: Profile }) {
  const missingCols = p.missing.filter((m) => m.missing > 0);
  const outlierCols = p.numeric.filter((n) => n.outliers && n.outliers.count > 0).sort((a, b) => b.outliers!.count - a.outliers!.count);
  return (
    <div className="space-y-6">
      <Card title="Detected data quality issues" subtitle="Issues already present in the uploaded data (before any controlled corruption)">
        <ul className="space-y-2">
          {p.quality_flags.length === 0 && <li className="text-sm text-muted">No issues flagged.</li>}
          {p.quality_flags.map((f, i) => (
            <li key={i} className="flex gap-2 text-[13.5px]">
              <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${f.level === "warn" ? "bg-warn" : f.level === "ok" ? "bg-rem" : "bg-base"}`} />
              <span className="text-ink-2">{f.text}</span>
            </li>
          ))}
        </ul>
      </Card>
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Missing values by column" subtitle={missingCols.length ? `${missingCols.length} column(s) contain missing values` : "No missing values in this dataset"}>
          {missingCols.length ? <HBar items={missingCols.map((m) => ({ label: m.name, value: m.pct, sub: `(${fmtInt(m.missing)})` }))} valueFmt={(v) => `${v.toFixed(1)}%`} max={100} color="#b8512e" />
            : <p className="text-sm text-muted">Every cell has a value. Missing-value experiments will inject missingness under a controlled MCAR mechanism.</p>}
        </Card>
        <Card title="Potential outliers (IQR rule)" subtitle="Values outside Q1 − 1.5·IQR and Q3 + 1.5·IQR; unusual, not necessarily wrong">
          {outlierCols.length ? <HBar items={outlierCols.slice(0, 12).map((n) => ({ label: n.name, value: n.outliers!.count, sub: `(${n.outliers!.pct}%)` }))} valueFmt={fmtInt} color="#a86a12" />
            : <p className="text-sm text-muted">No values outside the IQR fences.</p>}
        </Card>
      </div>
      {missingCols.length > 0 && <MissingMap p={p} />}
    </div>
  );
}

function MissingMap({ p }: { p: Profile }) {
  const m = p.missing_map;
  const cols = m.columns;
  return (
    <Card title="Missingness pattern" subtitle={`${m.rows.length} sampled rows × ${cols.length} columns; dark cells are missing`}>
      <div className="overflow-x-auto">
        <div className="grid gap-px" style={{ gridTemplateColumns: `repeat(${cols.length}, minmax(6px, 1fr))`, minWidth: cols.length * 8 }}>
          {m.rows.flatMap((r, i) => r.map((v, j) => <div key={`${i}-${j}`} className="h-[5px]" style={{ background: v ? "#b8512e" : "#e9eef6" }} title={v ? `${cols[j]} missing (row ${m.row_index[i]})` : undefined} />))}
        </div>
      </div>
    </Card>
  );
}

function PreviewTab({ id }: { id: string }) {
  const pv = useAsync(() => engine.preview(id, 50), [id]);
  if (pv.loading) return <Loading />;
  if (pv.error) return <ErrorBox error={pv.error} />;
  const { columns, rows, total_rows } = pv.data!;
  return (
    <Card title="Preview" subtitle={`First ${rows.length} of ${fmtInt(total_rows)} rows (the original file is unchanged)`} pad={false}>
      <div className="max-h-[520px] overflow-auto">
        <table className="table-clean text-[12.5px]">
          <thead className="sticky top-0 bg-surface"><tr><th className="num">#</th>{columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td className="num text-muted">{i + 1}</td>
                {columns.map((c) => {
                  const v = r[c];
                  return <td key={c} className={`whitespace-nowrap ${typeof v === "number" ? "num" : ""}`}>{v === null || v === undefined || v === "" ? <span className="rounded bg-corr-soft px-1 text-[11px] text-corr">NA</span> : String(v)}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function SchemaTab({ ds, onSaved }: { ds: Dataset; onSaved: (d: Dataset) => void }) {
  const [edits, setEdits] = useState<Record<string, { type?: string; role?: string }>>({});
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<Error | null>(null);
  const schema = useMemo(() => ds.schema ?? [], [ds.schema]);
  const value = (c: ColumnSchema, k: "type" | "role") => edits[c.name]?.[k] ?? c[k];
  const set = (c: ColumnSchema, k: "type" | "role", v: string) => setEdits((e) => ({ ...e, [c.name]: { ...e[c.name], [k]: v } }));

  const save = async () => {
    setBusy(true);
    setErr(null);
    try {
      const merged = currentOverrides(ds);
      for (const [k, v] of Object.entries(edits)) {
        const col = schema.find((c) => c.name === k)!;
        const next = { ...merged[k], ...v };
        if (next.type === col.inferred_type) delete next.type;
        if (next.role === col.inferred_role) delete next.role;
        if (Object.keys(next).length) merged[k] = next;
        else delete merged[k];
      }
      const nd = await engine.updateSchema(ds.id, merged, ds.target, ds.task_type);
      setEdits({});
      onSaved(nd);
    } catch (e) {
      setErr(e as Error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card title="Columns and inferred types" subtitle="Types and roles are inferred automatically. Override them if the inference is wrong (for example a numeric code that is really categorical)."
      actions={Object.keys(edits).length > 0 ? <button className="btn-primary" onClick={save} disabled={busy}>{busy && <Spinner />} Save {Object.keys(edits).length} change(s)</button> : undefined} pad={false}>
      {err && <div className="p-4"><ErrorBox error={err} /></div>}
      <div className="overflow-x-auto">
        <table className="table-clean text-[13px]">
          <thead><tr><th>Column</th><th>Type <Tip text="Numeric columns are scaled for distance-based models; categorical columns are one-hot encoded." /></th><th>Role <Tip text="Only 'feature' columns are used by the models. Identifiers and constants are excluded automatically." /></th><th>Missing</th><th>Unique</th><th>Examples</th></tr></thead>
          <tbody>
            {schema.map((c) => (
              <tr key={c.name} className={c.is_target ? "bg-base-soft/40" : ""}>
                <td className="font-medium text-ink">{c.name}{c.is_target && <span className="chip ml-2">target</span>}{c.notes.length > 0 && <div className="mt-0.5 max-w-[280px] text-[11.5px] font-normal text-muted">{c.notes.join("; ")}</div>}</td>
                <td>
                  <select className="input w-auto py-1 text-[12.5px]" value={value(c, "type")} disabled={c.is_target} onChange={(e) => set(c, "type", e.target.value)}>
                    <option value="numeric">numeric</option><option value="categorical">categorical</option>
                  </select>
                </td>
                <td>
                  <select className="input w-auto py-1 text-[12.5px]" value={value(c, "role")} disabled={c.is_target} onChange={(e) => set(c, "role", e.target.value)}>
                    <option value="feature">feature</option><option value="excluded">excluded</option>
                    {(c.inferred_role === "identifier" || c.inferred_role === "constant") && <option value={c.inferred_role}>{c.inferred_role} (inferred)</option>}
                  </select>
                </td>
                <td className="num whitespace-nowrap">{fmtInt(c.missing)} <span className="text-muted">({c.missing_pct}%)</span></td>
                <td className="num">{fmtInt(c.unique)}</td>
                <td className="max-w-[220px] truncate font-mono text-[11.5px] text-muted">{c.examples.join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

