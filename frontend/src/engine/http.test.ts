import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createHttpEngine } from "./http";
import { EngineError } from "./types";

const store = new Map<string, string>();
beforeEach(() => {
  vi.stubGlobal("localStorage", { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => store.set(k, v) });
});
afterEach(() => {
  vi.unstubAllGlobals();
  store.clear();
});

function mockFetch(status: number, body: unknown) {
  const fn = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify(body), { status }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

describe("REST engine", () => {
  it("sends the same workspace id on every request", async () => {
    const f = mockFetch(200, []);
    const e = createHttpEngine();
    await e.history();
    await e.listDatasets();
    const ids = f.mock.calls.map((c) => (c[1]!.headers as Record<string, string>)["X-Workspace-Id"]);
    expect(ids[0]).toMatch(/^[0-9a-f]{32}$/);
    expect(ids[1]).toBe(ids[0]);
  });

  it("posts experiment configs as JSON to /api/experiments/run", async () => {
    const f = mockFetch(201, { id: "x", status: "completed" });
    const e = createHttpEngine();
    const cfg = { dataset_id: "d", target: "y", issue: "missing" as const, corruption: { severity: "low" }, remediation: { method: "median" }, model: { name: "logistic_regression" } };
    await e.run(cfg);
    const [url, init] = f.mock.calls[0];
    expect(url).toBe("/api/experiments/run");
    expect(init!.method).toBe("POST");
    expect(JSON.parse(init!.body as string)).toEqual(cfg);
  });

  it("turns API errors into EngineError with the server's message", async () => {
    mockFetch(400, { error: { code: "bad_model", message: "Choose a model." } });
    const e = createHttpEngine();
    const err = await e.validate({} as never).catch((x) => x);
    expect(err).toBeInstanceOf(EngineError);
    expect(err.message).toBe("Choose a model.");
    expect(err.code).toBe("bad_model");
    expect(err.status).toBe(400);
  });

  it("builds history filters into the query string and skips empty ones", async () => {
    const f = mockFetch(200, []);
    await createHttpEngine().history({ issue: "outliers", model: "", search: "adult" });
    expect(f.mock.calls[0][0]).toBe("/api/history?issue=outliers&search=adult");
  });

  it("asks for confirmation when clearing history", async () => {
    const f = mockFetch(200, { deleted: 3 });
    await createHttpEngine().clearHistory();
    expect(f.mock.calls[0][0]).toBe("/api/history?confirm=true");
    expect(f.mock.calls[0][1]!.method).toBe("DELETE");
  });
});
