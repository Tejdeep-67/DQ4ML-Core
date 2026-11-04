/// <reference types="vite/client" />
interface ImportMetaEnv {
  readonly VITE_ENGINE?: "browser" | "server" | "auto";
  readonly VITE_API_URL?: string;
}
