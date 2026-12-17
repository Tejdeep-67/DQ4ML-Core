// REST client for the FastAPI backend (used by `npm run build:server` and local development).
import type { Engine, ExperimentConfig, HistoryFilters, PaperStudyConfig } from "./types";
import { EngineError } from "./types";

const BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

function workspaceId(): string {
  const key = "dq4ml.workspace";
  let id = localStorage.getItem(key);
  if (!id) {
    id = crypto.randomUUID().replace(/-/g, "");
    localStorage.setItem(key, id);
  }
  return id;
}

async function request<T>(method: string, url: string, body?: unknown, form?: FormData): Promise<T> {
  const headers: Record<string, string> = { "X-Workspace-Id": workspaceId() };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(BASE + url, { method, headers, body: form ?? (body !== undefined ? JSON.stringify(body) : undefined) });
  } catch {
    throw new EngineError("Cannot reach the DQ4ML-Core API. Is the backend running (uvicorn app.main:app)?", "network", 0);
  }
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) {
    const err = data?.error ?? {};
    throw new EngineError(err.message ?? `Request failed (${res.status})`, err.code ?? "error", res.status, err.details);
  }
  return data as T;
}

const qs = (o: Record<string, string | number | null | undefined>) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(o)) if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : "";
};

export function createHttpEngine(): Engine {
  return {
    kind: "server",
    meta: () => request("GET", "/api/meta"),
    samples: () => request("GET", "/api/samples"),
    loadSample: (key) => request("POST", `/api/datasets/samples/${encodeURIComponent(key)}`),
    upload: (file) => {
      const form = new FormData();
      form.append("file", file);
      return request("POST", "/api/datasets/upload", undefined, form);
    },
    listDatasets: () => request("GET", "/api/datasets"),
    getDataset: (id) => request("GET", `/api/datasets/${id}`),
    preview: (id, rows = 20) => request("GET", `/api/datasets/${id}/preview${qs({ rows })}`),
    profile: (id, target, taskType) => request("GET", `/api/datasets/${id}/profile${qs({ target, task_type: taskType })}`),
    updateSchema: (id, overrides, target, taskType) =>
      request("PUT", `/api/datasets/${id}/schema`, { overrides, target, task_type: taskType ?? null }),
    deleteDataset: (id) => request("DELETE", `/api/datasets/${id}`),
    validate: (cfg: ExperimentConfig) => request("POST", "/api/experiments/validate", cfg),
    corruptPreview: (cfg) => request("POST", "/api/experiments/remediate", cfg),
    qualityCheck: (id, target) => request("POST", `/api/datasets/${id}/quality${qs({ target })}`),
    runStudy: async (cfg: PaperStudyConfig, onProgress) => {
      onProgress?.("running", "Running Controlled Experiment Study on FastAPI backend (Clean vs Degraded vs S1 vs S2 across models)");
      return request("POST", "/api/experiments/study", cfg);
    },
    run: async (cfg, onProgress) => {
      onProgress?.("running", "Running on the server: baseline, corrupted and remediated conditions");
      return request("POST", "/api/experiments/run", cfg);
    },
    getExperiment: (id) => request("GET", `/api/history/${id}`),
    history: (filters: HistoryFilters = {}) => request("GET", `/api/history${qs({ ...filters })}`),
    deleteExperiment: (id) => request("DELETE", `/api/history/${id}`),
    clearHistory: () => request("DELETE", "/api/history?confirm=true"),
    compare: (ids) => request("POST", "/api/experiments/compare", { ids }),
  };
}
