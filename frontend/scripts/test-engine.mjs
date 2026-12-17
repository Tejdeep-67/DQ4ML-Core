// Runs the in-browser engine (Pyodide + dq4ml) in Node and checks a full experiment end to end.
// Usage: npm run engine && npm run test:engine
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadPyodide } from "pyodide";

const here = path.dirname(fileURLToPath(import.meta.url));
const pub = path.resolve(here, "..", "public");
const samples = path.resolve(here, "..", "..", "data", "samples");
const manifest = JSON.parse(fs.readFileSync(path.join(pub, "engine", "manifest.json"), "utf8"));

let failures = 0;
const check = (cond, msg) => { console.log(`${cond ? "ok  " : "FAIL"} ${msg}`); if (!cond) failures++; };

const t0 = Date.now();
const py = await loadPyodide({ indexURL: path.join(pub, "pyodide") + "/" });
await py.loadPackage(manifest.packages.map((p) => path.join(pub, "pyodide", JSON.parse(fs.readFileSync(path.join(pub, "pyodide", "pyodide-lock.json"))).packages[p].file_name)), { messageCallback: () => {} });
py.unpackArchive(new Uint8Array(fs.readFileSync(path.join(pub, "engine", manifest.imblearn_wheel))), "wheel");
py.unpackArchive(new Uint8Array(fs.readFileSync(path.join(pub, "engine", "dq4ml.zip"))), "zip", { extractDir: "/home/pyodide/engine" });
py.runPython("import sys; sys.path.insert(0, '/home/pyodide/engine')");
py.runPython("from dq4ml.rpc import Rpc; rpc = Rpc('/tmp/dq4ml.sqlite', '/tmp/dq4ml-data')");
console.log(`engine loaded in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
const rpc = py.globals.get("rpc");
const call = (method, params = {}) => {
  const out = JSON.parse(rpc.call(method, JSON.stringify(params)));
  if (!out.ok) throw new Error(`${method}: ${out.error.message}`);
  return out.data;
};

// the data quality checks (dq4ml.quality) run in the same in-browser engine
{
  py.FS.writeFile("/tmp/bc.csv", new Uint8Array(fs.readFileSync(path.join(samples, "breast_cancer_wisconsin.csv"))));
  const tq = Date.now();
  const q = JSON.parse(py.runPython(`import json, pandas as pd
from dq4ml.quality import analyze
r = analyze(pd.read_csv('/tmp/bc.csv'), 'diagnosis', name='bc')
json.dumps({'score': r.score, 'issues': len(r.issues), 'failed': [c['name'] for c in r.data['checks'] if c['status'] == 'failed'],
            'ran': [c['name'] for c in r.data['checks'] if c['status'] == 'ran']})`));
  console.log(`quality in browser engine: score ${q.score}, ${q.issues} issues, ${((Date.now() - tq) / 1000).toFixed(1)}s`);
  check(q.failed.length === 0 && q.ran.length >= 12 && q.score > 80 && q.score <= 100, `dq4ml.quality runs in Pyodide (${q.ran.length} checks ran, none failed)`);
}

const meta = call("meta");
check(meta.engine === "browser" && meta.versions["scikit-learn"] === "1.7.0", `meta: ${meta.versions.runtime}, sklearn ${meta.versions["scikit-learn"]}, imblearn ${meta.versions["imbalanced-learn"]}`);

const upload = (file) => {
  py.FS.writeFile("/tmp/up.bin", new Uint8Array(fs.readFileSync(path.join(samples, file))));
  return call("upload", { path: "/tmp/up.bin", filename: file });
};
const bc = upload("breast_cancer_wisconsin.csv");
check(bc.rows === 569, "upload breast cancer (569 rows)");
const ds = call("update_schema", { id: bc.id, target: "diagnosis", task_type: "classification" });
check(ds.target_analysis.valid, "target valid");
const prof = call("profile", { id: bc.id });
check(prof.overview.rows === 569 && prof.target.balance.n_classes === 2, "profile");

const cfg = { dataset_id: bc.id, target: "diagnosis", issue: "imbalance", corruption: { severity: "high" },
  remediation: { method: "smote" }, model: { name: "random_forest", params: { n_estimators: 50 } }, repeats: 2,
  explain: { rows: 30 }, split: { test_size: 0.2, seed: 42 } };
let t = Date.now();
const exp = call("run", { config: cfg });
const res = exp.result;
check(exp.status === "completed", `RF + SMOTE experiment completed in ${((Date.now() - t) / 1000).toFixed(1)}s`);
check(["baseline", "corrupted", "remediated"].every((c) => res.conditions[c].metrics.f1 > 0), `F1 baseline ${res.comparison.f1.baseline.toFixed(4)} corrupted ${res.comparison.f1.corrupted.toFixed(4)} remediated ${res.comparison.f1.remediated.toFixed(4)}`);
check(res.shap.conditions.baseline.method.startsWith("TreeSHAP") && res.shap.conditions.baseline.additivity_max_error < 1e-6, "TreeSHAP in browser, additive");
check(res.statistics.per_row.tests[0].test === "McNemar", "McNemar computed");
fs.writeFileSync(path.resolve(here, "..", ".engine-test-result.json"), JSON.stringify(res));

const wine = upload("wine_quality_red.csv");
check(wine.delimiter === "semicolon", "semicolon file detected");
call("update_schema", { id: wine.id, target: "quality", task_type: "regression" });
t = Date.now();
const r2 = call("run", { config: { dataset_id: wine.id, target: "quality", task_type: "regression", issue: "missing",
  corruption: { severity: "medium" }, remediation: { method: "knn" }, model: { name: "knn_regressor" }, explain: { rows: 15, kernel_samples: 256 } } });
check(r2.status === "completed" && r2.result.primary_metric === "rmse", `regression KNN-imputation run in ${((Date.now() - t) / 1000).toFixed(1)}s, RMSE base ${r2.result.comparison.rmse.baseline.toFixed(4)}`);

// Paper-matched Controlled Experiment Study (5 models incl. real XGBoost + S1 vs S2 + stats)
t = Date.now();
const study = call("run_study", {
  config: {
    dataset_id: bc.id,
    target: "diagnosis",
    issue: "mislabeled",
    severity: "medium",
    models: ["logistic_regression", "decision_tree", "random_forest", "svm", "xgboost"],
    repeats: 2,
  },
});
check(study.status === "completed" && study.result.kind === "paper_study", `paper study (5 models incl. real XGBoost) in ${((Date.now() - t) / 1000).toFixed(1)}s`);
check(Boolean(study.result.per_model.xgboost?.conditions?.clean?.f1?.mean), `XGBoost clean F1 = ${(study.result.per_model.xgboost?.conditions?.clean?.f1?.mean * 100).toFixed(2)}%`);
check(study.result.statistical_comparisons.length === 8, "8 paired statistical comparisons computed at alpha=0.05");
const qc = call("quality_check", { id: bc.id, target: "diagnosis" });
check(qc.score.overall > 80 && qc.markdown.length > 50, `quality_check RPC score ${qc.score.overall}`);

const hist = call("history");
check(hist.length === 3, "history has 3 experiments");
const again = call("get_experiment", { id: exp.id });
check(JSON.stringify(again.result.comparison) === JSON.stringify(res.comparison), "experiment reloads from SQLite");
console.log(failures ? `${failures} check(s) failed` : "all engine checks passed");
process.exit(failures ? 1 : 0);
