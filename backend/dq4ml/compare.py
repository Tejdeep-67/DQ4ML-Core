"""Multi-experiment comparison.

Experiments are grouped by task type (classification metrics are never ranked
against regression metrics). Paired statistical tests are only run between
experiments whose runs used identical test rows (same dataset, target, test
size and seeds - verified with the stored test-row fingerprints).
"""
import itertools

import numpy as np

from .metrics import metric_info
from .stats import adjust_family, mcnemar, wilcoxon_paired

FACTORS = ("dataset_name", "target", "issue", "severity", "remediation", "model")


def _entry(row, result, cfg):
    pm = result["primary_metric"]
    comp = result["comparison"]
    return {
        "id": row.id, "label": row.label, "dataset_id": row.dataset_id, "dataset_name": row.dataset_name,
        "created_at": row.created_at, "task_type": row.task_type, "target": row.target, "issue": row.issue,
        "severity": row.severity, "severity_value": row.severity_value, "remediation": row.remediation,
        "model": row.model, "seed": row.seed, "repeats": row.repeats, "primary_metric": pm,
        "test_size": cfg["split"]["test_size"],
        "metrics": {m: {k: comp[m].get(k) for k in ("baseline", "corrupted", "remediated")} for m in comp},
        "recovery": {m: comp[m].get("recovery", {}).get("value") for m in comp},
        "recovery_status": {m: comp[m].get("recovery", {}).get("status") for m in comp},
        "fingerprints": [r["test_fingerprint"] for r in result.get("runs", [])],
        "_runs": result.get("runs", []),
        "_preds": result.get("predictions_run1"),
    }


def _pair_key(e):
    return (e["dataset_id"], e["target"], e["task_type"], e["test_size"], tuple(e["fingerprints"]))


def compare_experiments(items):
    """items: list of (row, result_dict, config_dict) for completed experiments."""
    entries = [_entry(r, res, cfg) for r, res, cfg in items]
    out = {"n": len(entries), "groups": [], "warnings": []}
    tasks = sorted({e["task_type"] for e in entries})
    if len(tasks) > 1:
        out["warnings"].append("The selection mixes classification and regression experiments. They are shown in separate groups; "
                               "their metrics (e.g. accuracy vs RMSE) are not comparable and are never ranked together.")
    for task in tasks:
        es = [e for e in entries if e["task_type"] == task]
        metrics = list(metric_info(task).keys())
        primaries = sorted({e["primary_metric"] for e in es})
        varying = [f for f in FACTORS if len({str(e[f]) for e in es}) > 1]
        group = {"task_type": task, "metrics": metrics,
                 "metric_info": metric_info(task),
                 "primary_metrics": primaries,
                 "varying_factors": varying,
                 "experiments": [{k: v for k, v in e.items() if not k.startswith("_")} for e in es]}
        if len(primaries) > 1:
            group["note"] = f"The experiments use different primary metrics ({', '.join(primaries)}). The tables show every metric so they can be compared on the same one."
        datasets = {e["dataset_id"] for e in es}
        if len(datasets) > 1:
            group.setdefault("notes", []).append(
                "Different datasets have different baseline difficulty. Compare recovery percentages and differences "
                "relative to each experiment's own baseline rather than raw scores.")
        # ranking by recovery on each metric, within the group
        rankings = {}
        for m in metrics:
            info = metric_info(task)[m]
            scored = [e for e in es if e["metrics"][m]["remediated"] is not None]
            sign = -1 if info["higher_is_better"] else 1
            by_score = sorted(scored, key=lambda e: sign * e["metrics"][m]["remediated"])
            rec = [e for e in es if e["recovery"][m] is not None]
            by_rec = sorted(rec, key=lambda e: -e["recovery"][m])
            rankings[m] = {"by_remediated_score": [e["id"] for e in by_score], "by_recovery": [e["id"] for e in by_rec]}
        group["rankings"] = rankings
        group["pairwise"] = _pairwise(es)
        out["groups"].append(group)
    return out


def _pairwise(es):
    tests, mc = [], []
    pairs = list(itertools.combinations(es, 2))[:45]
    for a, b in pairs:
        if _pair_key(a) != _pair_key(b):
            continue
        name_a = a["label"] or f"{a['remediation']} / {a['model']}"
        name_b = b["label"] or f"{b['remediation']} / {b['model']}"
        if name_a == name_b:
            name_a, name_b = f"{name_a} ({a['id'][:6]})", f"{name_b} ({b['id'][:6]})"
        pm = a["primary_metric"] if a["primary_metric"] == b["primary_metric"] else None
        if pm:
            va = [r["metrics"]["remediated"].get(pm) for r in a["_runs"]]
            vb = [r["metrics"]["remediated"].get(pm) for r in b["_runs"]]
            if None not in va and None not in vb and len(va) == len(vb):
                t = wilcoxon_paired(va, vb, name_a, name_b, unit=f"remediated {pm} per run (paired by seed)")
                t["ids"] = [a["id"], b["id"]]
                tests.append(t)
        pa, pb = a["_preds"], b["_preds"]
        if pa and pb and pa["y_test"] == pb["y_test"]:
            t = mcnemar(pa["y_test"], pa["remediated"], pb["remediated"], "A", "B")
            t["comparison"] = f"{name_a} vs {name_b} (remediated models, run 1)"
            t["ids"] = [a["id"], b["id"]]
            mc.append(t)
    result = {"wilcoxon_across_runs": adjust_family(tests) if tests else [],
              "mcnemar_run1": adjust_family(mc) if mc else []}
    if not tests and not mc:
        result["note"] = ("No pair of selected experiments shares the same dataset, target, test size and random seeds, so "
                          "no paired test is valid. Run strategies on the same dataset with the same seed and repeats to compare them statistically.")
    return result
