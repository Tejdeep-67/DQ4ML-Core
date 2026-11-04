// Picks the engine for this build and exposes its loading status to React.
import { useSyncExternalStore } from "react";
import { createBrowserEngine } from "./browser";
import { createHttpEngine } from "./http";
import type { Engine, EngineStatus } from "./types";

export * from "./types";

const mode = (import.meta.env.VITE_ENGINE as string | undefined) ?? "server";

let status: EngineStatus =
  mode === "browser"
    ? { kind: "browser", phase: "loading", progress: 0, message: "Starting the Python engine" }
    : { kind: "server", phase: "ready", progress: 1, message: "Connected to the FastAPI backend" };
const listeners = new Set<() => void>();
const setStatus = (s: EngineStatus) => {
  status = s;
  listeners.forEach((l) => l());
};

export const engine: Engine = mode === "browser" ? createBrowserEngine(setStatus) : createHttpEngine();

export function useEngineStatus(): EngineStatus {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => status,
  );
}
