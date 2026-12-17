import clsx from "clsx";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  FileJson,
  FileText,
  FileUp,
  Info,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Card, ErrorBox, Spinner } from "../components/ui";
import { engine, useEngineStatus, type Dataset, type QualityReport, type Sample } from "../engine";
import { fmtInt } from "../lib/format";

function downloadText(filename: string, content: string, mime: string) {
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

export default function QualityChecks() {
  const status = useEngineStatus();
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [activeDs, setActiveDs] = useState<Dataset | null>(null);
  const [target, setTarget] = useState<string>("");
  const [running, setRunning] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [report, setReport] = useState<QualityReport | null>(null);
  const [severityFilter, setSeverityFilter] = useState<string>("all");
  const [err, setErr] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (status.phase !== "ready") return;
    let alive = true;
    Promise.all([engine.listDatasets(), engine.samples()])
      .then(([ds, sm]) => {
        if (!alive) return;
        setDatasets(ds);
        setSamples(sm);
        if (ds.length > 0 && !selectedId) setSelectedId(ds[0].id);
      })
      .catch(() => {});
    return () => { alive = false; };
  }, [status.phase]);

  useEffect(() => {
    if (!selectedId || status.phase !== "ready") {
      setActiveDs(null);
      return;
    }
    let alive = true;
    engine.getDataset(selectedId).then((d) => {
      if (!alive) return;
      setActiveDs(d);
      setTarget(d.target ?? "");
    }).catch(() => {});
    return () => { alive = false; };
  }, [selectedId, status.phase]);

  const runAudit = async (dsId = selectedId, tgt = target) => {
    if (!dsId) return;
    setErr(null);
    setRunning(true);
    try {
      const r = await engine.qualityCheck(dsId, tgt || null);
      setReport(r);
    } catch (e: unknown) {
      setErr((e as Error)?.message ?? "Quality check failed.");
    } finally {
      setRunning(false);
    }
  };

  const handleUpload = async (file: File) => {
    setErr(null);
    setUploading(true);
    try {
      const ds = await engine.upload(file);
      setDatasets(await engine.listDatasets());
      setSelectedId(ds.id);
      setReport(null);
    } catch (e: unknown) {
      setErr((e as Error)?.message ?? "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleSample = async (key: string) => {
    setErr(null);
    setRunning(true);
    try {
      const ds = await engine.loadSample(key);
      setDatasets(await engine.listDatasets());
      setSelectedId(ds.id);
      setTarget(ds.target ?? "");
      const r = await engine.qualityCheck(ds.id, ds.target ?? null);
      setReport(r);
    } catch (e: unknown) {
      setErr((e as Error)?.message ?? "Failed to run sample audit.");
    } finally {
      setRunning(false);
    }
  };

  const issues = (report?.issues ?? []).filter(
    (it) => severityFilter === "all" || it.severity === severityFilter,
  );

  const dims = Object.entries(report?.score?.dimensions ?? {}).filter(([, v]) => v !== null);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-5">
        <div className="max-w-3xl">
          <div className="inline-flex items-center gap-1.5 rounded-full bg-slate-200/80 px-3 py-1 text-[11px] font-semibold text-slate-800">
            <ShieldCheck className="h-3.5 w-3.5 text-sky-700" />
            Supporting Feature · Pre-Training Data Quality Audit
          </div>
          <h1 className="mt-2.5 text-2xl sm:text-3xl font-semibold text-ink">Quality Checks</h1>
          <p className="mt-1.5 text-sm text-ink-2">
            Separate from Controlled Experiments: inspect any tabular CSV <em>before</em> training to detect existing missing or disguised-missing values, duplicates, outliers, type errors, label issues, and target leakage. Powered live by <code className="rounded bg-line-2 px-1.5 py-0.5 text-xs font-mono">dq4ml.quality.analyze</code>.
          </p>
        </div>
        <a
          href="/dashboard/"
          target="_blank"
          rel="noreferrer"
          className="btn-secondary text-xs"
        >
          Sample Benchmark Reports <ExternalLink className="h-3.5 w-3.5" />
        </a>
      </div>

      {err && <ErrorBox error={err} />}

      <Card className="card-pad">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <h2 className="text-base font-semibold">Select Dataset to Audit</h2>
          <div className="flex flex-wrap gap-2">
            <input
              ref={fileRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUpload(f);
                e.target.value = "";
              }}
            />
            <button
              className="btn-secondary text-xs"
              disabled={uploading || status.phase !== "ready"}
              onClick={() => fileRef.current?.click()}
            >
              {uploading ? <Spinner className="h-3.5 w-3.5" /> : <FileUp className="h-3.5 w-3.5" />}
              Upload CSV
            </button>
            {samples.slice(0, 2).map((s) => (
              <button
                key={s.key}
                className="btn-secondary text-xs"
                disabled={running || status.phase !== "ready"}
                onClick={() => handleSample(s.key)}
              >
                <Sparkles className="h-3.5 w-3.5 text-sky-600" />
                Audit {s.name}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-12 items-end">
          <div className="md:col-span-5">
            <label className="label">Dataset</label>
            <select className="input" value={selectedId} onChange={(e) => setSelectedId(e.target.value)}>
              <option value="">— Choose dataset —</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({fmtInt(d.rows)} rows × {d.columns} cols)
                </option>
              ))}
            </select>
          </div>
          <div className="md:col-span-4">
            <label className="label">Target Column (optional — enables leakage & label checks)</label>
            <select className="input" value={target} onChange={(e) => setTarget(e.target.value)} disabled={!activeDs}>
              <option value="">None (feature-only audit)</option>
              {(activeDs?.schema ?? []).map((c) => (
                <option key={c.name} value={c.name}>{c.name}</option>
              ))}
            </select>
          </div>
          <div className="md:col-span-3">
            <button
              className="btn-primary w-full"
              disabled={!selectedId || running || status.phase !== "ready"}
              onClick={() => runAudit()}
            >
              {running ? <Spinner className="h-4 w-4 text-white" /> : <ShieldCheck className="h-4 w-4" />}
              Run Quality Checks
            </button>
          </div>
        </div>
      </Card>

      {report && (
        <div className="space-y-6">
          {/* Score & Dimensions */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Card className="card-pad lg:col-span-4 flex flex-col justify-between bg-gradient-to-br from-slate-900 to-sky-950 text-white border-0">
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-wider text-sky-300">Overall Quality Score</div>
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-baseline gap-1.5 whitespace-nowrap">
                    <span className="text-4xl font-bold num">{report.score.overall.toFixed(1)}</span>
                    <span className="text-base text-slate-300">/ 100</span>
                  </div>
                  <span className="whitespace-nowrap rounded-xl bg-sky-500/20 border border-sky-400/40 px-3 py-1 text-base font-bold text-sky-200">
                    Grade {report.score.grade}
                  </span>
                </div>
                <p className="mt-3 text-xs text-slate-300">
                  {report.dataset_name} · {fmtInt(report.dataset.rows)} rows × {report.dataset.columns} cols · audited in {report.runtime_seconds.toFixed(2)}s
                </p>
              </div>
              <div className="mt-5 flex gap-2">
                <button
                  className="btn bg-white/10 text-white hover:bg-white/20 text-xs flex-1"
                  onClick={() => downloadText(`${report.dataset_name}-quality.json`, JSON.stringify(report, null, 2), "application/json")}
                >
                  <FileJson className="h-3.5 w-3.5" /> JSON
                </button>
                <button
                  className="btn bg-white/10 text-white hover:bg-white/20 text-xs flex-1"
                  onClick={() => downloadText(`${report.dataset_name}-quality.md`, report.markdown, "text/markdown")}
                >
                  <FileText className="h-3.5 w-3.5" /> Markdown
                </button>
              </div>
            </Card>

            <Card className="card-pad lg:col-span-8">
              <div className="eyebrow">Dimension Scores</div>
              <h3 className="text-lg font-semibold mt-0.5 mb-4">Quality Breakdown by Dimension</h3>
              <div className="space-y-3">
                {dims.map(([dim, val]) => {
                  const score = Number(val ?? 0);
                  const barColor = score >= 85 ? "bg-emerald-500" : score >= 65 ? "bg-amber-500" : "bg-red-500";
                  return (
                    <div key={dim} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="font-semibold capitalize text-ink">{dim.replace(/_/g, " ")}</span>
                        <span className="num font-semibold text-ink-2">{score.toFixed(1)} / 100</span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-line-2">
                        <div className={clsx("h-full rounded-full transition-all", barColor)} style={{ width: `${Math.min(100, Math.max(2, score))}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </Card>
          </div>

          {/* Issues / Findings */}
          <Card className="card-pad">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div>
                <div className="eyebrow">Audit Findings ({report.issues.length} total)</div>
                <h3 className="text-lg font-semibold mt-0.5">Detected Data Quality Issues</h3>
              </div>
              <div className="flex gap-1 rounded-xl bg-line-2 p-1">
                {["all", "error", "warning", "info"].map((sv) => (
                  <button
                    key={sv}
                    onClick={() => setSeverityFilter(sv)}
                    className={clsx(
                      "rounded-lg px-3 py-1 text-xs font-semibold capitalize cursor-pointer",
                      severityFilter === sv ? "bg-surface text-navy shadow-sm" : "text-muted hover:text-ink",
                    )}
                  >
                    {sv}
                  </button>
                ))}
              </div>
            </div>

            {issues.length === 0 ? (
              <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-4 text-sm text-emerald-900 flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                No issues found for this filter.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="table-clean">
                  <thead>
                    <tr>
                      <th>Severity</th>
                      <th>Dimension</th>
                      <th>Column</th>
                      <th>Finding</th>
                    </tr>
                  </thead>
                  <tbody>
                    {issues.map((it, i) => (
                      <tr key={i}>
                        <td>
                          <span
                            className={clsx(
                              "inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize",
                              it.severity === "error"
                                ? "bg-red-100 text-red-800"
                                : it.severity === "warning"
                                  ? "bg-amber-100 text-amber-800"
                                  : "bg-sky-100 text-sky-800",
                            )}
                          >
                            {it.severity === "error" ? (
                              <AlertCircle className="h-3 w-3" />
                            ) : it.severity === "warning" ? (
                              <AlertTriangle className="h-3 w-3" />
                            ) : (
                              <Info className="h-3 w-3" />
                            )}
                            {it.severity}
                          </span>
                        </td>
                        <td className="capitalize text-xs font-medium text-ink-2">{it.dimension.replace(/_/g, " ")}</td>
                        <td className="font-mono text-xs text-ink">{it.column || "—"}</td>
                        <td className="text-xs text-ink-2">
                          <div className="text-ink font-medium">{it.message}</div>
                          {it.recommendation && <div className="mt-0.5 text-muted">{it.recommendation}</div>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </div>
      )}
    </div>
  );
}
