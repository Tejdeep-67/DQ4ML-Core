import { engine, useEngineStatus, type Experiment } from "../engine";
import { useAsync } from "./useAsync";

/** Loads a saved experiment by id — this is what makes result pages survive a refresh. */
export function useExperiment(id: string) {
  const status = useEngineStatus();
  const state = useAsync<Experiment>(() => engine.getExperiment(id), [id]);
  return { ...state, waiting: status.phase === "loading" };
}
