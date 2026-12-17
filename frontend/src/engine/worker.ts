/// <reference lib="webworker" />
// Web worker that hosts the Python engine (Pyodide + backend/dq4ml) for the static build.
// Every experiment really trains scikit-learn models here, inside the visitor's browser.
// Datasets and the SQLite history live in IndexedDB (Emscripten IDBFS), so they survive a refresh.

interface PyProxyFn { (...args: unknown[]): unknown; destroy?: () => void }
interface Pyodide {
  loadPackage(names: string[], opts?: { messageCallback?: (m: string) => void }): Promise<void>;
  unpackArchive(buf: Uint8Array, format: string, opts?: { extractDir?: string }): void;
  runPython(code: string): unknown;
  globals: { get(name: string): { call: PyProxyFn } };
  FS: {
    mkdirTree(p: string): void;
    writeFile(p: string, d: Uint8Array): void;
    mount(fs: unknown, opts: object, p: string): void;
    syncfs(populate: boolean, cb: (err: unknown) => void): void;
    filesystems: Record<string, unknown>;
  };
}

type Req = { id: number; method: string; params?: Record<string, unknown>; file?: ArrayBuffer };

const ctx = self as unknown as {
  postMessage(msg: unknown): void;
  onmessage: ((e: MessageEvent<Req>) => void) | null;
  location: Location;
};

const root = new URL(import.meta.env.BASE_URL || "/", ctx.location.origin).href;

const MUTATING = new Set(["upload", "update_schema", "delete_dataset", "run", "run_study", "delete_experiment", "clear_history"]);
let rpc: { call: PyProxyFn } | null = null;
let py: Pyodide | null = null;
let persistent = false;
let samplesCache: Record<string, unknown>[] | null = null;

const status = (phase: string, progress: number, message: string, extra: Record<string, unknown> = {}) =>
  ctx.postMessage({ type: "status", phase, progress, message, ...extra });

async function fetchBytes(url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url} (${res.status})`);
  return new Uint8Array(await res.arrayBuffer());
}

function syncfs(populate: boolean): Promise<void> {
  return new Promise((resolve) => {
    if (!py || !persistent) return resolve();
    py.FS.syncfs(populate, (err) => {
      if (err) console.warn("IndexedDB sync failed", err);
      resolve();
    });
  });
}

async function boot() {
  const t0 = performance.now();
  status("loading", 0.02, "Downloading the Python runtime");
  const manifest = await (await fetch(`${root}engine/manifest.json`)).json();
  const mod = await import(/* @vite-ignore */ `${root}pyodide/pyodide.mjs`);
  py = (await mod.loadPyodide({ indexURL: `${root}pyodide/` })) as Pyodide;
  status("loading", 0.25, "Loading NumPy, pandas, SciPy and scikit-learn");
  let loaded = 0;
  const total = manifest.packages.length;
  await py.loadPackage(manifest.packages, {
    messageCallback: (m: string) => {
      if (m.startsWith("Loaded")) {
        loaded = Math.min(total, loaded + (m.split(",").length || 1));
      }
      status("loading", 0.25 + 0.55 * (loaded / total), "Loading NumPy, pandas, SciPy and scikit-learn");
    },
  });
  status("loading", 0.82, "Installing imbalanced-learn and the DQ4ML engine");
  py.unpackArchive(await fetchBytes(`${root}engine/${manifest.imblearn_wheel}`), "wheel");
  py.unpackArchive(await fetchBytes(`${root}engine/${manifest.engine_zip}?v=${manifest.engine_hash}`), "zip", { extractDir: "/home/pyodide/engine" });

  status("loading", 0.9, "Opening your local experiment history");
  try {
    py.FS.mkdirTree("/persist");
    py.FS.mount(py.FS.filesystems.IDBFS, {}, "/persist");
    persistent = true;
    await syncfs(true);
  } catch (e) {
    persistent = false;
    console.warn("IndexedDB is not available; history will last only for this tab", e);
  }
  py.runPython(`
import sys
sys.path.insert(0, "/home/pyodide/engine")
from dq4ml.rpc import Rpc
rpc = Rpc("${persistent ? "/persist" : "/tmp"}/dq4ml.sqlite", "${persistent ? "/persist" : "/tmp"}/datasets")
`);
  rpc = py.globals.get("rpc");
  await syncfs(false);
  status("ready", 1, `Python engine ready in ${((performance.now() - t0) / 1000).toFixed(1)} s`, { persistent });
}

function callPy(method: string, params: Record<string, unknown>, id: number): unknown {
  if (!rpc) throw new Error("engine not ready");
  const progress = (stage: string, message: string) => ctx.postMessage({ type: "progress", id, stage: String(stage), message: String(message) });
  const raw = rpc.call(method, JSON.stringify(params), method === "run" ? progress : undefined) as string;
  const out = JSON.parse(raw);
  if (!out.ok) {
    const err = new Error(out.error?.message ?? "Engine error") as Error & { code?: string; status?: number; details?: unknown };
    err.code = out.error?.code;
    err.status = out.status;
    err.details = out.error?.details;
    throw err;
  }
  return out.data;
}

async function samples(): Promise<Record<string, unknown>[]> {
  if (!samplesCache) {
    const res = await fetch(`${root}samples/catalog.json`);
    samplesCache = res.ok ? await res.json() : [];
  }
  return samplesCache!;
}

async function handle(req: Req): Promise<unknown> {
  const p = req.params ?? {};
  if (req.method === "samples") return samples();
  if (req.method === "load_sample") {
    const item = (await samples()).find((s) => s.key === p.key);
    if (!item) throw Object.assign(new Error(`Sample '${p.key}' not found.`), { code: "not_found", status: 404 });
    py!.FS.writeFile(`/tmp/up_${req.id}.bin`, await fetchBytes(`${root}samples/${item.file}`));
    const ds = callPy("upload", { path: `/tmp/up_${req.id}.bin`, filename: item.file, name: item.name }, req.id) as { id: string };
    const out = callPy("update_schema", { id: ds.id, target: item.target, task_type: item.task_type }, req.id);
    await syncfs(false);
    return out;
  }
  if (req.method === "upload") {
    py!.FS.writeFile(`/tmp/up_${req.id}.bin`, new Uint8Array(req.file!));
    p.path = `/tmp/up_${req.id}.bin`;
  }
  const out = callPy(req.method, p, req.id);
  if (MUTATING.has(req.method)) await syncfs(false);
  return out;
}

const ready = boot().catch((e) => {
  status("error", 0, `The Python engine could not start: ${e?.message ?? e}`);
  throw e;
});

// Requests are handled strictly one at a time (Python is single-threaded).
let chain: Promise<unknown> = Promise.resolve();
ctx.onmessage = (e) => {
  const req = e.data;
  chain = chain.then(async () => {
    try {
      await ready;
      const data = await handle(req);
      ctx.postMessage({ type: "result", id: req.id, ok: true, data });
    } catch (err) {
      const x = err as Error & { code?: string; status?: number; details?: unknown };
      ctx.postMessage({ type: "result", id: req.id, ok: false, error: { message: x.message, code: x.code ?? "error", status: x.status ?? 500, details: x.details } });
    }
  });
};
