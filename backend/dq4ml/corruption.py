"""Controlled corruption engine.

Corruption is only ever applied to a copy of the TRAINING partition. The test
partition stays clean so every condition is evaluated on identical rows.
Every function is deterministic for a given numpy Generator seed and returns a
report describing exactly what was changed.
"""
import math

import numpy as np
import pandas as pd

from .errors import DQError

SEVERITY_PRESETS = {
    "missing": {"low": 0.05, "medium": 0.10, "high": 0.20},
    "outliers": {"low": 0.05, "medium": 0.10, "high": 0.20},
    "imbalance": {"low": 2.0, "medium": 5.0, "high": 10.0},
}

OUTLIER_METHODS = {
    "extreme": "Extreme-value injection: mean +/- magnitude x standard deviation",
    "iqr": "IQR-based perturbation: Q3 + magnitude x IQR (or Q1 - magnitude x IQR)",
}


def resolve_severity(issue: str, severity: str, custom_value=None) -> float:
    if severity == "custom":
        if custom_value is None:
            raise DQError("A custom severity needs a value.", code="bad_severity")
        v = float(custom_value)
        if issue in ("missing", "outliers"):
            if v > 1:  # allow percentages like 15 -> 0.15
                v = v / 100.0
            if not (0 < v <= 0.9):
                raise DQError("Custom corruption rate must be between 0% and 90%.", code="bad_severity")
        else:
            if not (1 < v <= 1000):
                raise DQError("Custom imbalance ratio must be above 1 (for example 3 means 3:1).", code="bad_severity")
        return v
    try:
        return SEVERITY_PRESETS[issue][severity]
    except KeyError:
        raise DQError(f"Unknown severity '{severity}' for {issue}.", code="bad_severity")


def inject_missing(X: pd.DataFrame, columns: list, rate: float, strategy: str, rng: np.random.Generator):
    Xc = X.copy()
    cols = [c for c in columns if c in Xc.columns]
    if not cols:
        raise DQError("Select at least one feature column for missing-value corruption.", code="no_columns")
    n = len(Xc)
    per_col = {}
    if strategy == "columnwise":
        for c in cols:
            avail = np.flatnonzero(Xc[c].notna().to_numpy())
            k = min(int(round(rate * n)), max(len(avail) - 1, 0))
            if k <= 0:
                continue
            rows = rng.choice(avail, size=k, replace=False)
            Xc.iloc[rows, Xc.columns.get_loc(c)] = np.nan
            per_col[c] = int(k)
    elif strategy == "random":
        mask = Xc[cols].notna().to_numpy()
        avail = np.flatnonzero(mask.ravel())
        k = int(round(rate * n * len(cols)))
        k = min(k, len(avail))
        flat = rng.choice(avail, size=k, replace=False) if k > 0 else np.array([], dtype=int)
        r_idx, c_idx = np.divmod(flat, len(cols))
        for j, c in enumerate(cols):
            rows = r_idx[c_idx == j]
            # never let a column become entirely missing
            if len(rows) >= Xc[c].notna().sum():
                rows = rows[: max(int(Xc[c].notna().sum()) - 1, 0)]
            if len(rows):
                Xc.iloc[rows, Xc.columns.get_loc(c)] = np.nan
                per_col[c] = int(len(rows))
    else:
        raise DQError("Missing-value strategy must be 'random' or 'columnwise'.", code="bad_strategy")
    total = int(sum(per_col.values()))
    selected_cells = n * len(cols)
    report = {
        "issue": "missing",
        "strategy": strategy,
        "requested_rate": rate,
        "cells_modified": total,
        "cells_in_selected_columns": int(selected_cells),
        "actual_rate": round(total / selected_cells, 6) if selected_cells else 0.0,
        "actual_rate_all_features": round(total / (n * Xc.shape[1]), 6) if n else 0.0,
        "affected_columns": [{"column": c, "cells": v, "pct": round(100.0 * v / n, 3)} for c, v in per_col.items()],
        "rows_with_any_missing": int(Xc[cols].isna().any(axis=1).sum()),
        "train_rows": int(n),
        "target_modified": False,
    }
    return Xc, report


def inject_imbalance(X: pd.DataFrame, y: pd.Series, minority_class: str, ratio: float, rng: np.random.Generator):
    counts = y.value_counts()
    if minority_class is None:
        minority_class = counts.index[-1]
    minority_class = str(minority_class)
    if minority_class not in counts.index:
        raise DQError(f"Class '{minority_class}' is not present in the training data.", code="bad_class")
    others = counts.drop(minority_class)
    if others.empty:
        raise DQError("Imbalance needs at least two classes.", code="bad_class")
    n_major = int(others.max())
    current = int(counts[minority_class])
    current_ratio = n_major / current
    target_n = int(math.floor(n_major / ratio))
    if target_n < 2:
        raise DQError(
            f"A {ratio:g}:1 ratio would leave fewer than 2 training rows of class '{minority_class}'. Use a lower ratio.",
            code="ratio_too_high",
        )
    if target_n >= current:
        raise DQError(
            f"The training data is already at {current_ratio:.2f}:1 for class '{minority_class}', "
            f"so a {ratio:g}:1 imbalance cannot be created by removing rows. Choose a higher ratio or another class.",
            code="ratio_not_reachable",
        )
    idx_min = np.flatnonzero((y == minority_class).to_numpy())
    keep_min = rng.choice(idx_min, size=target_n, replace=False)
    drop = np.setdiff1d(idx_min, keep_min)
    keep = np.setdiff1d(np.arange(len(y)), drop)
    Xc = X.iloc[keep].reset_index(drop=True)
    yc = y.iloc[keep].reset_index(drop=True)
    after = yc.value_counts()
    report = {
        "issue": "imbalance",
        "minority_class": minority_class,
        "requested_ratio": ratio,
        "achieved_ratio": round(float(n_major / target_n), 4),
        "ratio_before": round(float(current_ratio), 4),
        "rows_removed": int(len(drop)),
        "train_rows_before": int(len(y)),
        "train_rows_after": int(len(yc)),
        "distribution_before": {str(k): int(v) for k, v in counts.items()},
        "distribution_after": {str(k): int(after.get(k, 0)) for k in counts.index},
        "method": "random undersampling of the chosen class in the training partition only",
    }
    return Xc, yc, report


def inject_outliers(X: pd.DataFrame, columns: list, rate: float, magnitude: float, method: str, rng: np.random.Generator):
    if method not in OUTLIER_METHODS:
        raise DQError("Outlier method must be 'extreme' or 'iqr'.", code="bad_method")
    if not (0 < magnitude <= 100):
        raise DQError("Outlier magnitude must be between 0 and 100.", code="bad_magnitude")
    Xc = X.copy()
    cols = [c for c in columns if c in Xc.columns]
    if not cols:
        raise DQError("Select at least one numeric column for outlier corruption.", code="no_columns")
    n = len(Xc)
    k = int(round(rate * n))
    per_col, examples = [], []
    for c in cols:
        x = Xc[c].to_numpy(dtype=float)
        finite = x[np.isfinite(x)]
        if finite.size < 2 or k == 0:
            continue
        mean, std = float(finite.mean()), float(finite.std(ddof=1))
        q1, q3 = np.percentile(finite, [25, 75])
        iqr = float(q3 - q1)
        rows = rng.choice(n, size=min(k, n), replace=False)
        signs = rng.choice([-1.0, 1.0], size=len(rows))
        if method == "extreme":
            spread = std if std > 0 else (abs(mean) if mean != 0 else 1.0)
            new = mean + signs * magnitude * spread
        else:
            spread = iqr if iqr > 0 else (std if std > 0 else 1.0)
            new = np.where(signs > 0, q3 + magnitude * spread, q1 - magnitude * spread)
        old = x[rows].copy()
        x = x.copy()
        x[rows] = new
        Xc[c] = x
        per_col.append({"column": c, "cells": int(len(rows)), "pct": round(100.0 * len(rows) / n, 3),
                        "value_range_after": [float(np.min(new)), float(np.max(new))]})
        for o, nv in list(zip(old, new))[:3]:
            examples.append({"column": c, "before": float(o), "after": float(nv)})
    total = int(sum(p["cells"] for p in per_col))
    report = {
        "issue": "outliers",
        "method": method,
        "method_description": OUTLIER_METHODS[method],
        "requested_rate": rate,
        "magnitude": magnitude,
        "cells_modified": total,
        "actual_rate": round(total / (n * len(cols)), 6) if n and cols else 0.0,
        "affected_columns": per_col,
        "examples": examples[:12],
        "train_rows": int(n),
    }
    return Xc, report
