"""Performance differences and recovery percentages.

Recovery (higher is better):  (remediated - corrupted) / (baseline - corrupted) x 100
Recovery (lower is better):   (corrupted - remediated) / (corrupted - baseline) x 100

A recovery percentage is only reported when corruption actually made the
metric worse by more than the smallest change the test set can measure.
Otherwise the denominator is noise and the percentage would mislead.
"""
from .metrics import metric_info


def min_measurable_change(metric: str, baseline: float, n_test: int) -> float:
    if metric in ("mae", "mse", "rmse"):
        return max(abs(baseline) * 0.005, 1e-12)
    if metric == "r2":
        return 0.005
    # classification scores move in steps of roughly one test row
    return max(1.0 / max(n_test, 1), 1e-12)


def compare_metric(metric: str, task_type: str, b, c, r, n_test: int) -> dict:
    info = metric_info(task_type)[metric]
    hib = info["higher_is_better"]
    out = {"metric": metric, "label": info["label"], "higher_is_better": hib, "baseline": b, "corrupted": c, "remediated": r}
    if b is None or c is None or r is None:
        out["recovery"] = {"value": None, "status": "undefined", "note": "The metric is undefined for at least one condition."}
        return out
    sign = 1.0 if hib else -1.0
    degradation = sign * (b - c)          # > 0 means corruption hurt
    gain = sign * (r - c)                 # > 0 means remediation helped
    vs_baseline = sign * (r - b)          # > 0 means remediated beat baseline
    out.update({
        "corrupted_minus_baseline": c - b,
        "remediated_minus_corrupted": r - c,
        "remediated_minus_baseline": r - b,
        "degradation": degradation,
        "improvement_over_corrupted": gain,
    })
    if metric != "r2" and abs(b) > 1e-12:
        out["corrupted_pct_change"] = 100.0 * (c - b) / abs(b)
        out["remediated_pct_change"] = 100.0 * (r - b) / abs(b)
    else:
        out["corrupted_pct_change"] = None
        out["remediated_pct_change"] = None
    floor = min_measurable_change(metric, b, n_test)
    if degradation <= 0:
        rec = {"value": None, "status": "no_degradation",
               "note": "Corruption did not make this metric worse, so there was nothing to recover."}
    elif degradation < floor:
        rec = {"value": None, "status": "below_noise",
               "note": f"Corruption changed this metric by less than the smallest measurable change ({floor:.4g}); a recovery percentage would be dominated by noise."}
    else:
        value = 100.0 * gain / degradation
        if value > 100.0 + 1e-9:
            status, note = "exceeded_baseline", "Remediation did better than the clean baseline on this metric."
        elif value >= 100.0 - 1e-9:
            status, note = "full", "Remediation fully recovered the baseline value."
        elif value > 0:
            status, note = "partial", "Remediation recovered part of the lost performance."
        elif value == 0:
            status, note = "none", "Remediation did not change this metric."
        else:
            status, note = "harmful", "Remediation made this metric worse than leaving the corruption untreated."
        rec = {"value": value, "status": status, "note": note}
    rec["min_measurable_change"] = floor
    out["recovery"] = rec
    out["beats_baseline"] = vs_baseline > 0
    return out


def compare_conditions(task_type, metrics_by_condition: dict, n_test: int) -> dict:
    base = metrics_by_condition["baseline"]
    out = {}
    for m in metric_info(task_type):
        out[m] = compare_metric(m, task_type, base.get(m), metrics_by_condition["corrupted"].get(m),
                                metrics_by_condition["remediated"].get(m), n_test)
    return out
