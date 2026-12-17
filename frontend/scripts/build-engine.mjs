// Prepares the in-browser Python engine under public/:
//   public/pyodide/  - Pyodide runtime + the wheels the engine needs (self-hosted, sha256-checked)
//   public/engine/   - dq4ml.zip (the backend's engine package) + imbalanced-learn wheel + manifest
// The engine is the SAME Python code as backend/dq4ml, zipped at build time.
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { zipSync } from "fflate";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");
const repo = path.resolve(root, "..");
const pyodidePkg = path.join(root, "node_modules", "pyodide");
const version = JSON.parse(fs.readFileSync(path.join(pyodidePkg, "package.json"), "utf8")).version;
const outPy = path.join(root, "public", "pyodide");
const outEngine = path.join(root, "public", "engine");
const CDN = `https://cdn.jsdelivr.net/pyodide/v${version}/full/`;
const NEEDED = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "sqlalchemy", "sqlite3"];
const IMBLEARN = { name: "imbalanced-learn", version: "0.14.0" };

const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");
fs.mkdirSync(outPy, { recursive: true });
fs.mkdirSync(outEngine, { recursive: true });

async function download(url, dest, expectedSha) {
  if (fs.existsSync(dest) && (!expectedSha || sha256(fs.readFileSync(dest)) === expectedSha)) return false;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download failed ${res.status} ${url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (expectedSha && sha256(buf) !== expectedSha) throw new Error(`sha256 mismatch for ${url}`);
  fs.writeFileSync(dest, buf);
  return true;
}

// 1. runtime files from the npm package
for (const f of ["pyodide.mjs", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]) {
  fs.copyFileSync(path.join(pyodidePkg, f), path.join(outPy, f));
}

// pyodide.asm.js is CommonJS; keep Node (used by the engine test) from treating it as ESM
fs.writeFileSync(path.join(outPy, "package.json"), JSON.stringify({ type: "commonjs" }) + "\n");

// 2. package wheels (with dependencies) listed in the lock file
const lock = JSON.parse(fs.readFileSync(path.join(pyodidePkg, "pyodide-lock.json"), "utf8"));
const want = new Set();
const walk = (name) => {
  if (want.has(name)) return;
  const p = lock.packages[name];
  if (!p) throw new Error(`package ${name} not in pyodide lock`);
  want.add(name);
  p.depends.forEach(walk);
};
NEEDED.forEach(walk);
let fetched = 0;
for (const name of want) {
  const p = lock.packages[name];
  if (await download(CDN + p.file_name, path.join(outPy, p.file_name), p.sha256)) fetched++;
}

// 3. imbalanced-learn (pure Python wheel) from PyPI, hash checked against PyPI's metadata
const meta = await (await fetch(`https://pypi.org/pypi/${IMBLEARN.name}/${IMBLEARN.version}/json`)).json();
const wheel = meta.urls.find((u) => u.filename.endsWith("py3-none-any.whl"));
await download(wheel.url, path.join(outEngine, wheel.filename), wheel.digests.sha256);

// 4. the dq4ml engine package itself
const srcDir = path.join(repo, "backend", "dq4ml");
const files = {};
const addDir = (dir, prefix) => {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (e.name === "__pycache__") continue;
    const full = path.join(dir, e.name);
    if (e.isDirectory()) addDir(full, `${prefix}${e.name}/`);
    else if (e.name.endsWith(".py")) files[`${prefix}${e.name}`] = new Uint8Array(fs.readFileSync(full));
  }
};
addDir(srcDir, "dq4ml/");
const zip = Buffer.from(zipSync(files, { level: 9, mtime: new Date("2026-01-01T00:00:00Z") }));
const zipSha = sha256(zip).slice(0, 12);
fs.writeFileSync(path.join(outEngine, "dq4ml.zip"), zip);

// 5. sample datasets are served next to the app
const samplesSrc = path.join(repo, "data", "samples");
const samplesOut = path.join(root, "public", "samples");
fs.mkdirSync(samplesOut, { recursive: true });
for (const f of fs.readdirSync(samplesSrc)) {
  if (f.endsWith(".csv") || f === "catalog.json") fs.copyFileSync(path.join(samplesSrc, f), path.join(samplesOut, f));
}

const manifest = {
  pyodide: version,
  packages: [...want],
  imblearn_wheel: wheel.filename,
  engine_zip: "dq4ml.zip",
  engine_hash: zipSha,
  engine_files: Object.keys(files).length,
};
fs.writeFileSync(path.join(outEngine, "manifest.json"), JSON.stringify(manifest, null, 2));
console.log(`engine ready: pyodide ${version}, ${want.size} packages (${fetched} downloaded), dq4ml ${Object.keys(files).length} files (${zipSha})`);
