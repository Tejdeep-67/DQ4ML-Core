import { Database, FileUp, Trash2 } from "lucide-react";
import { useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Card, Empty, ErrorBox, Loading, PageHeader, Spinner } from "../components/ui";
import { engine, useEngineStatus, type Dataset } from "../engine";
import { fmtBytes, fmtDate, fmtInt, TASK_LABEL } from "../lib/format";
import { useMeta } from "../lib/meta";
import { useAsync } from "../lib/useAsync";

export default function Datasets() {
  const nav = useNavigate();
  const { meta } = useMeta();
  const status = useEngineStatus();
  const list = useAsync(() => engine.listDatasets(), []);
  const samples = useAsync(() => engine.samples(), []);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [drag, setDrag] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const maxBytes = meta?.limits.max_upload_bytes;

  const onFile = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    if (!/\.(csv|txt|tsv)$/i.test(file.name)) {
      setError(new Error("Please choose a CSV file (.csv, .tsv or .txt)."));
      return;
    }
    if (maxBytes && file.size > maxBytes) {
      setError(new Error(`The file is ${fmtBytes(file.size)}; the limit for this engine is ${fmtBytes(maxBytes)}.`));
      return;
    }
    setBusy("upload");
    try {
      const ds = await engine.upload(file);
      nav(`/datasets/${ds.id}`);
    } catch (e) {
      setError(e as Error);
    } finally {
      setBusy(null);
    }
  };

  const loadSample = async (key: string) => {
    setError(null);
    setBusy(key);
    try {
      const ds = await engine.loadSample(key);
      nav(`/datasets/${ds.id}`);
    } catch (e) {
      setError(e as Error);
    } finally {
      setBusy(null);
    }
  };

  const remove = async (d: Dataset) => {
    if (!confirm(`Delete the dataset “${d.name}”? Saved experiments keep their results.`)) return;
    try {
      await engine.deleteDataset(d.id);
      list.reload();
    } catch (e) {
      setError(e as Error);
    }
  };

  const waiting = status.phase === "loading";

  return (
    <div className="space-y-8">
      <PageHeader eyebrow="Step 1" title="Datasets">
        Upload a tabular dataset as CSV, or start from one of the public sample datasets. The original file is never modified;
        every experiment works on copies.
      </PageHeader>

      <ErrorBox error={error} title="Could not load the dataset" />

      <div className="grid gap-6 lg:grid-cols-[1.1fr_1fr]">
        <Card title="Upload a CSV" subtitle={`Comma, semicolon, tab or pipe separated; UTF-8 or Latin-1.${maxBytes ? ` Up to ${fmtBytes(maxBytes)}, ${fmtInt(meta?.limits.max_rows)} rows.` : ""}`}>
          <button type="button" onClick={() => input.current?.click()} disabled={!!busy}
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); onFile(e.dataTransfer.files[0]); }}
            className={`flex w-full flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors ${drag ? "border-navy bg-base-soft/60" : "border-line hover:border-ink-2/30 hover:bg-paper/60"}`}>
            {busy === "upload" ? <Spinner className="h-6 w-6 text-navy" /> : <FileUp className="h-7 w-7 text-navy" />}
            <div className="mt-3 font-medium text-ink">{busy === "upload" ? "Reading and validating…" : "Drop a CSV here or click to choose"}</div>
            <div className="mt-1 text-[12.5px] text-muted">{waiting ? "The file will be processed as soon as the Python engine is ready." : "Header row required. Encoding and delimiter are detected automatically."}</div>
          </button>
          <input ref={input} type="file" accept=".csv,.tsv,.txt,text/csv" className="hidden" onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = ""; }} />
        </Card>

        <Card title="Sample datasets" subtitle="Public benchmark datasets bundled with the project" pad={false}>
          {samples.loading ? <div className="px-6"><Loading /></div> : samples.error ? <div className="p-5"><ErrorBox error={samples.error} /></div> : (
            <ul className="divide-y divide-line-2">
              {(samples.data ?? []).map((s) => (
                <li key={s.key} className="flex items-center gap-3 px-5 py-3 sm:px-6">
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[14px] font-medium text-ink">{s.name}</div>
                    <div className="truncate text-[12px] text-muted">{TASK_LABEL[s.task_type]} · target <span className="font-mono">{s.target}</span> · {fmtInt(s.rows)} × {s.columns}</div>
                  </div>
                  <button className="btn-secondary px-3 py-1.5 text-[13px]" disabled={!!busy} onClick={() => loadSample(s.key)} title={s.description}>
                    {busy === s.key ? <Spinner /> : null} Load
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <Card title="Your datasets" subtitle={status.kind === "browser" ? "Stored in this browser (IndexedDB)" : "Stored on the server for this browser's workspace"} pad={false}>
        {list.loading && !list.data ? <div className="px-6"><Loading text={waiting ? "Waiting for the engine" : "Loading"} /></div> : list.error ? <div className="p-5"><ErrorBox error={list.error} /></div> : (list.data ?? []).length === 0 ? (
          <Empty icon={<Database className="h-5 w-5" />} title="No datasets yet">Upload a CSV or load a sample dataset to begin.</Empty>
        ) : (
          <div className="overflow-x-auto">
            <table className="table-clean">
              <thead><tr><th>Name</th><th>Rows × cols</th><th>Target</th><th>Task</th><th>Size</th><th>Added</th><th /></tr></thead>
              <tbody>
                {list.data!.map((d) => (
                  <tr key={d.id} className="hover:bg-paper/50">
                    <td className="max-w-[260px]"><Link to={`/datasets/${d.id}`} className="font-medium text-ink hover:text-accent">{d.name}</Link><div className="truncate text-[11.5px] text-muted">{d.filename}</div></td>
                    <td className="num whitespace-nowrap">{fmtInt(d.rows)} × {d.columns}</td>
                    <td className="font-mono text-[12.5px]">{d.target ?? <span className="font-sans text-muted">not set</span>}</td>
                    <td>{d.task_type ? TASK_LABEL[d.task_type] : "—"}</td>
                    <td className="num whitespace-nowrap">{fmtBytes(d.size_bytes)}</td>
                    <td className="whitespace-nowrap text-muted">{fmtDate(d.created_at)}</td>
                    <td className="whitespace-nowrap text-right">
                      {d.target && <Link to={`/experiment/new?dataset=${d.id}`} className="mr-1 text-[13px] font-medium text-accent hover:underline">Experiment</Link>}
                      <button className="btn-ghost px-2 py-1" aria-label={`Delete ${d.name}`} onClick={() => remove(d)}><Trash2 className="h-4 w-4" /></button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
