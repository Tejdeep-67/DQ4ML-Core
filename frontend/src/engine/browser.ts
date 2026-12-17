// Client side of the in-browser engine: talks to worker.ts with request ids.
import type { Engine, EngineStatus, ProgressFn } from "./types";
import { EngineError } from "./types";

type Listener = (s: EngineStatus) => void;

export function createBrowserEngine(onStatus: Listener): Engine {
  let worker: Worker | null = null;
  let nextId = 1;
  const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: unknown) => void; progress?: ProgressFn }>();
  let blocked: EngineError | null = null;

  const start = () => {
    worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent) => {
      const m = e.data;
      if (m.type === "status") {
        onStatus({ kind: "browser", phase: m.phase, progress: m.progress, message: m.message, persistent: m.persistent });
      } else if (m.type === "progress") {
        pending.get(m.id)?.progress?.(m.stage, m.message);
      } else if (m.type === "result") {
        const p = pending.get(m.id);
        if (!p) return;
        pending.delete(m.id);
        if (m.ok) p.resolve(m.data);
        else p.reject(new EngineError(m.error.message, m.error.code, m.error.status, m.error.details));
      }
    };
    worker.onerror = (e) => {
      onStatus({ kind: "browser", phase: "error", progress: 0, message: `The Python engine crashed: ${e.message || "unknown error"}` });
      for (const p of pending.values()) p.reject(new EngineError("The Python engine stopped. Reload the page to restart it.", "engine_crashed", 500));
      pending.clear();
    };
  };

  // Only one tab may own the local database at a time (two tabs would overwrite each other's IndexedDB copy).
  const lockReady: Promise<void> = new Promise((resolve) => {
    const locks = (navigator as Navigator & { locks?: LockManager }).locks;
    if (!locks) {
      start();
      return resolve();
    }
    locks.request("dq4ml-core-engine", { ifAvailable: true }, (lock) => {
      if (!lock) {
        blocked = new EngineError("DQ4ML-Core is already open in another tab of this browser. Close it (or use that tab) so both don't write to the same local history.", "other_tab", 409);
        onStatus({ kind: "browser", phase: "error", progress: 0, message: blocked.message });
        resolve();
        return undefined;
      }
      start();
      resolve();
      return new Promise<void>(() => {}); // hold the lock for the life of the tab
    });
  });

  const call = async <T>(method: string, params: Record<string, unknown> = {}, progress?: ProgressFn, file?: ArrayBuffer): Promise<T> => {
    await lockReady;
    if (blocked) throw blocked;
    const id = nextId++;
    return new Promise<T>((resolve, reject) => {
      pending.set(id, { resolve: resolve as (v: unknown) => void, reject, progress });
      worker!.postMessage({ id, method, params, file }, file ? [file] : []);
    });
  };

  return {
    kind: "browser",
    meta: () => call("meta"),
    samples: () => call("samples"),
    loadSample: (key) => call("load_sample", { key }),
    upload: async (file) => {
      const buf = await file.arrayBuffer();
      return call("upload", { filename: file.name }, undefined, buf);
    },
    listDatasets: () => call("list_datasets"),
    getDataset: (id) => call("get_dataset", { id }),
    preview: (id, rows = 20) => call("preview", { id, rows }),
    profile: (id, target, taskType) => call("profile", { id, target, task_type: taskType }),
    updateSchema: (id, overrides, target, taskType) => call("update_schema", { id, overrides, target, task_type: taskType }),
    deleteDataset: (id) => call("delete_dataset", { id }),
    validate: (cfg) => call("validate", { config: cfg }),
    corruptPreview: (cfg) => call("corrupt_preview", { config: cfg }),
    qualityCheck: (id, target) => call("quality_check", { id, target }),
    runStudy: (cfg, onProgress) => call("run_study", { config: cfg }, onProgress),
    run: (cfg, onProgress) => call("run", { config: cfg }, onProgress),
    getExperiment: (id) => call("get_experiment", { id }),
    history: (filters = {}) => call("history", { filters }),
    deleteExperiment: (id) => call("delete_experiment", { id }),
    clearHistory: () => call("clear_history"),
    compare: (ids) => call("compare", { ids }),
  };
}
