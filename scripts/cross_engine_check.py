"""Runs the same experiment as frontend/scripts/test-engine.mjs with CPython and
checks that the browser (Pyodide) engine produced identical metrics.

    cd frontend && npm run engine && npm run test:engine
    cd ../backend && python ../scripts/cross_engine_check.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

from dq4ml.service import Service  # noqa: E402
from dq4ml.store import Store  # noqa: E402

browser_path = os.path.join(HERE, "..", "frontend", ".engine-test-result.json")
if not os.path.exists(browser_path):
    sys.exit("Run `npm run test:engine` in frontend/ first.")
d = tempfile.mkdtemp()
s = Service(Store(f"sqlite:///{d}/x.sqlite", d))
with open(os.path.join(HERE, "..", "data", "samples", "breast_cancer_wisconsin.csv"), "rb") as fh:
    ds = s.upload("w", "breast_cancer_wisconsin.csv", fh.read())
s.update_schema("w", ds["id"], {}, "diagnosis", "classification")
cfg = {"dataset_id": ds["id"], "target": "diagnosis", "issue": "imbalance", "corruption": {"severity": "high"},
       "remediation": {"method": "smote"}, "model": {"name": "random_forest", "params": {"n_estimators": 50}},
       "repeats": 2, "explain": {"rows": 30}, "split": {"test_size": 0.2, "seed": 42}}
cpy = s.run("w", cfg)["result"]
with open(browser_path) as fh:
    web = json.load(fh)
same = cpy["summary"] == web["summary"]
diff = max(abs(cpy["shap"]["conditions"][c]["mean_abs_shap"][k] - web["shap"]["conditions"][c]["mean_abs_shap"][k])
           for c in ("baseline", "corrupted", "remediated") for k in cpy["shap"]["conditions"][c]["mean_abs_shap"])
print(f"CPython: {cpy['versions']['runtime']}  |  browser: {web['versions']['runtime']}")
print(f"metric summaries identical: {same}")
print(f"largest difference in mean |SHAP|: {diff:.3g}")
sys.exit(0 if same and diff < 1e-9 else 1)
