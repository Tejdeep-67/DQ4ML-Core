"""Run a controlled benchmark grid with the real dq4ml engine and save the raw results.

Every number written here comes from training real models; nothing is estimated.
Usage (from the repo root, with the backend's requirements installed):

    python scripts/run_benchmark.py --out documentation/results --repeats 7 --workers 8

Grid: for each sample dataset x model x issue x severity x remediation method, one
experiment with `repeats` seeded runs (SHAP off to keep the grid fast).
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

from dq4ml.remediation import CATALOG  # noqa: E402

SAMPLES = os.path.join(HERE, "..", "data", "samples")
PLAN = {
    "breast_cancer": {"models": ["logistic_regression", "random_forest"], "issues": ["missing", "outliers", "imbalance"]},
    "adult": {"models": ["logistic_regression", "random_forest"], "issues": ["missing", "outliers", "imbalance"]},
    "wine_red": {"models": ["linear_regression", "random_forest_regressor"], "issues": ["missing", "outliers"]},
    "california": {"models": ["linear_regression", "random_forest_regressor"], "issues": ["missing", "outliers"]},
}
SEVERITIES = ["low", "medium", "high"]
RF_PARAMS = {"n_estimators": 100}


def run_group(dataset_key, model, issue, repeats, seed, raw_dir):
    """Run every severity/method for one dataset + model + issue in a private workspace.

    Each finished experiment is appended to raw_dir/<group>.jsonl, so an interrupted
    benchmark can be resumed without repeating work.
    """
    from dq4ml.errors import DQError
    from dq4ml.service import Service
    from dq4ml.store import Store

    d = tempfile.mkdtemp(prefix="dq4ml-bench-")
    svc = Service(Store(f"sqlite:///{d}/bench.sqlite", d), samples_dir=SAMPLES)
    ds = svc.load_sample("bench", dataset_key)
    raw_path = os.path.join(raw_dir, f"{dataset_key}__{model}__{issue}.jsonl")
    done = {}
    if os.path.exists(raw_path):
        for line in open(raw_path):
            r = json.loads(line)
            done[(r["severity"], r["method"])] = r
    rows = []
    for severity in SEVERITIES:
        for method in CATALOG[issue]:
            if (severity, method) in done:
                rows.append(done[(severity, method)])
                continue
            cfg = {
                "dataset_id": ds["id"], "target": ds["target"], "task_type": ds["task_type"], "issue": issue,
                "corruption": {"severity": severity}, "remediation": {"method": method},
                "model": {"name": model, "params": RF_PARAMS if "forest" in model else {}},
                "split": {"test_size": 0.2, "seed": seed}, "repeats": repeats,
                "explain": {"enabled": False}, "study_id": "benchmark",
            }
            t0 = time.perf_counter()
            try:
                exp = svc.run("bench", cfg)
            except DQError as err:  # the platform refuses the setting (e.g. row deletion would drop >50% of rows)
                exp = {"status": "refused", "error": str(err)}
            row = {"dataset": ds["name"], "dataset_key": dataset_key, "task": ds["task_type"], "model": model,
                   "issue": issue, "severity": severity, "severity_value": exp.get("severity_value"),
                   "method": method, "repeats": repeats, "status": exp["status"], "error": exp.get("error"),
                   "seconds": round(time.perf_counter() - t0, 2)}
            r = exp.get("result")
            if r:
                pm = r["primary_metric"]
                c = r["comparison"][pm]
                s = r["summary"]
                row.update({
                    "metric": pm, "test_rows": r["split"]["test_rows"],
                    "baseline": c["baseline"], "corrupted": c["corrupted"], "remediated": c["remediated"],
                    "baseline_std": s["baseline"][pm]["std"], "corrupted_std": s["corrupted"][pm]["std"],
                    "remediated_std": s["remediated"][pm]["std"],
                    "baseline_median": s["baseline"][pm]["median"], "corrupted_median": s["corrupted"][pm]["median"],
                    "remediated_median": s["remediated"][pm]["median"],
                    "baseline_max": s["baseline"][pm]["max"],
                    "recovery_pct": c["recovery"]["value"], "recovery_status": c["recovery"]["status"],
                    "train_rows_remediated": r["conditions"]["remediated"]["train_rows"],
                })
                for t in r["statistics"]["across_runs"]["tests"]:
                    if t["comparison"].lower().startswith("corrupted vs remediated") and t["test"].startswith("Wilcoxon"):
                        row["wilcoxon_p_holm_corr_vs_rem"] = t.get("p_holm") if t["applicable"] else None
                        row["wilcoxon_applicable"] = t["applicable"]
                for t in r["statistics"]["per_row"]["tests"]:
                    if t["comparison"].lower().startswith("corrupted vs remediated"):
                        row["per_row_test"] = t["test"]
                        row["per_row_p_holm_corr_vs_rem"] = t.get("p_holm") if t["applicable"] else None
            rows.append(row)
            with open(raw_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{dataset_key:13s} {model:24s} {issue:9s} {severity:6s} {method:18s} "
                  f"{row.get('baseline', float('nan')):.4f} {row.get('corrupted', float('nan')):.4f} "
                  f"{row.get('remediated', float('nan')):.4f} rec={row.get('recovery_pct')} ({row['seconds']}s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="documentation/results")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    raw_dir = os.path.join(args.out, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    jobs, rows = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        groups = [(k, m, i) for k, spec in PLAN.items() for m in spec["models"] for i in spec["issues"]]
        groups.sort(key=lambda g: ("forest" not in g[1], g[0] not in ("adult", "california")))  # slowest first
        for key, model, issue in groups:
            jobs.append(ex.submit(run_group, key, model, issue, args.repeats, args.seed, raw_dir))
        for f in as_completed(jobs):
            rows.extend(f.result())
    rows.sort(key=lambda r: (r["dataset_key"], r["model"], r["issue"], SEVERITIES.index(r["severity"]), r["method"]))
    order = max(rows, key=len)
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(order.keys()).index(k) if k in order else 99)
    with open(os.path.join(args.out, "benchmark.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    from dq4ml.experiment import library_versions
    meta = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "repeats": args.repeats, "seed": args.seed,
            "experiments": len(rows), "failed": sum(r["status"] == "failed" for r in rows),
            "refused": sum(r["status"] == "refused" for r in rows),
            "compute_seconds": round(sum(r["seconds"] for r in rows), 1), "versions": library_versions(), "plan": PLAN, "severities": SEVERITIES,
            "rf_params": RF_PARAMS, "test_size": 0.2}
    with open(os.path.join(args.out, "benchmark-meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps({k: meta[k] for k in ("experiments", "failed", "refused", "compute_seconds")}))


if __name__ == "__main__":
    main()
