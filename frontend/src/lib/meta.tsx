import { createContext, useContext, type ReactNode } from "react";
import { engine, type Meta } from "../engine";
import { useAsync } from "./useAsync";

const MetaContext = createContext<{ meta: Meta | null; error: Error | null }>({ meta: null, error: null });

export function MetaProvider({ children }: { children: ReactNode }) {
  const { data, error } = useAsync(() => engine.meta(), []);
  return <MetaContext.Provider value={{ meta: data, error }}>{children}</MetaContext.Provider>;
}

export const useMeta = () => useContext(MetaContext);
