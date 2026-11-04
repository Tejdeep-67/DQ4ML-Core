"""Automatic dataset profiling: overview, numeric and categorical statistics,
missingness, class balance and IQR-based potential outliers."""
import numpy as np
import pandas as pd

from .schema import coerce_numeric, _label

IQR_K = 1.5


def iqr_bounds(x: np.ndarray, k: float = IQR_K):
    q1, q3 = np.nanpercentile(x, [25, 75])
    iqr = q3 - q1
    return float(q1), float(q3), float(iqr), float(q1 - k * iqr), float(q3 + k * iqr)


def histogram(x: np.ndarray, bins: int = 20):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return []
    lo, hi = float(x.min()), float(x.max())
    if lo == hi:
        return [{"x0": lo, "x1": hi, "count": int(x.size)}]
    counts, edges = np.histogram(x, bins=bins, range=(lo, hi))
    return [{"x0": float(edges[i]), "x1": float(edges[i + 1]), "count": int(counts[i])} for i in range(len(counts))]


def numeric_profile(name: str, s: pd.Series) -> dict:
    x = coerce_numeric(s).to_numpy(dtype=float)
    finite = x[np.isfinite(x)]
    out = {"name": name, "count": int(finite.size), "missing": int(np.isnan(x).sum())}
    if finite.size == 0:
        return out
    q1, q3, iqr, lo, hi = iqr_bounds(finite)
    mask = (finite < lo) | (finite > hi)
    out.update(
        {
            "mean": float(finite.mean()),
            "median": float(np.median(finite)),
            "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
            "min": float(finite.min()),
            "max": float(finite.max()),
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "skew": float(pd.Series(finite).skew()) if finite.size > 2 else None,
            "histogram": histogram(finite),
            "outliers": {
                "method": f"IQR fences (Q1 - {IQR_K} IQR, Q3 + {IQR_K} IQR)",
                "lower_fence": lo,
                "upper_fence": hi,
                "count": int(mask.sum()),
                "pct": round(100.0 * mask.sum() / finite.size, 3),
            },
            "box": {
                "whisker_low": float(finite[finite >= lo].min()) if (finite >= lo).any() else lo,
                "q1": q1,
                "median": float(np.median(finite)),
                "q3": q3,
                "whisker_high": float(finite[finite <= hi].max()) if (finite <= hi).any() else hi,
                "outlier_sample": [float(v) for v in np.unique(finite[mask])[:40]],
            },
        }
    )
    return out


def categorical_profile(name: str, s: pd.Series, top: int = 15) -> dict:
    vals = s.dropna().map(_label)
    counts = vals.value_counts()
    total = int(counts.sum())
    cats = [{"value": k, "count": int(v), "pct": round(100.0 * v / total, 3)} for k, v in counts.head(top).items()]
    other = int(counts.iloc[top:].sum()) if len(counts) > top else 0
    return {
        "name": name,
        "count": total,
        "missing": int(s.isna().sum()),
        "unique": int(counts.size),
        "most_frequent": counts.index[0] if total else None,
        "most_frequent_count": int(counts.iloc[0]) if total else 0,
        "categories": cats,
        "other_count": other,
    }


def class_balance(y: pd.Series) -> dict:
    labels = y.dropna().map(_label)
    counts = labels.value_counts()
    if counts.empty:
        return {}
    majority, minority = counts.index[0], counts.index[-1]
    return {
        "classes": [{"label": k, "count": int(v), "pct": round(100.0 * v / counts.sum(), 3)} for k, v in counts.items()],
        "majority_class": majority,
        "minority_class": minority,
        "imbalance_ratio": round(float(counts.iloc[0] / counts.iloc[-1]), 4),
        "n_classes": int(counts.size),
    }


def missing_map(df: pd.DataFrame, max_rows: int = 120, seed: int = 0):
    """A small sample of rows showing which cells are missing (for a heat-map)."""
    n = len(df)
    if n == 0:
        return {"rows": [], "columns": list(df.columns)}
    if n > max_rows:
        idx = np.sort(np.random.default_rng(seed).choice(n, max_rows, replace=False))
    else:
        idx = np.arange(n)
    sub = df.iloc[idx].isna()
    return {"columns": list(df.columns), "row_index": [int(i) for i in idx], "rows": sub.astype(int).values.tolist()}


def profile_dataset(df: pd.DataFrame, schema: list, target: str | None = None, task_type: str | None = None) -> dict:
    n_rows, n_cols = df.shape
    by_name = {c["name"]: c for c in schema}
    numeric_cols = [c["name"] for c in schema if c["type"] == "numeric" and c["role"] == "feature" and c["name"] != target]
    cat_cols = [c["name"] for c in schema if c["type"] == "categorical" and c["role"] == "feature" and c["name"] != target]
    dup_rows = int(df.duplicated().sum())
    missing_cells = int(df.isna().sum().sum())

    missing = []
    for c in df.columns:
        m = int(df[c].isna().sum())
        missing.append({"name": c, "missing": m, "pct": round(100.0 * m / n_rows, 3) if n_rows else 0.0})

    numeric = [numeric_profile(c, df[c]) for c in numeric_cols]
    categorical = [categorical_profile(c, df[c]) for c in cat_cols]
    if target and target in df.columns:
        tcol = by_name[target]
        if (task_type or "") == "regression" or (task_type is None and tcol["type"] == "numeric" and df[target].nunique() > 20):
            target_profile = {"kind": "regression", "numeric": numeric_profile(target, df[target])}
        else:
            target_profile = {"kind": "classification", "balance": class_balance(df[target])}
    else:
        target_profile = None

    flags = []
    if missing_cells:
        cols = [m for m in missing if m["missing"] > 0]
        flags.append({"level": "warn", "issue": "missing", "text": f"{missing_cells:,} missing cells across {len(cols)} column(s)."})
    high_missing = [m["name"] for m in missing if m["pct"] >= 60]
    if high_missing:
        flags.append({"level": "warn", "issue": "missing", "text": f"Over 60% missing: {', '.join(high_missing[:8])}. Consider excluding these columns."})
    if dup_rows:
        flags.append({"level": "info", "issue": "duplicates", "text": f"{dup_rows:,} exact duplicate row(s) ({100*dup_rows/n_rows:.2f}%)."})
    consts = [c["name"] for c in schema if c["role"] == "constant"]
    if consts:
        flags.append({"level": "info", "issue": "constant", "text": f"Constant column(s) excluded from modelling: {', '.join(consts[:8])}."})
    ids = [c["name"] for c in schema if c["role"] == "identifier"]
    if ids:
        flags.append({"level": "info", "issue": "identifier", "text": f"Identifier-like column(s) excluded from modelling: {', '.join(ids[:8])}."})
    out_cols = [p for p in numeric if p.get("outliers", {}).get("count", 0) > 0]
    if out_cols:
        total = sum(p["outliers"]["count"] for p in out_cols)
        flags.append({
            "level": "info", "issue": "outliers",
            "text": f"{total:,} potential outlier value(s) by the IQR rule in {len(out_cols)} numeric column(s). "
                    "These are unusual values, not necessarily errors.",
        })
    if target_profile and target_profile["kind"] == "classification" and target_profile["balance"]:
        r = target_profile["balance"]["imbalance_ratio"]
        if r >= 1.5:
            flags.append({"level": "warn" if r >= 3 else "info", "issue": "imbalance",
                          "text": f"Class imbalance: majority/minority ratio is {r:.2f}:1."})
    if not flags:
        flags.append({"level": "ok", "issue": "none", "text": "No missing values, duplicates or constant columns were found."})

    return {
        "overview": {
            "rows": int(n_rows),
            "columns": int(n_cols),
            "numeric_features": len(numeric_cols),
            "categorical_features": len(cat_cols),
            "excluded_columns": len([c for c in schema if c["role"] != "feature"]),
            "missing_cells": missing_cells,
            "missing_cells_pct": round(100.0 * missing_cells / (n_rows * n_cols), 3) if n_rows else 0.0,
            "duplicate_rows": dup_rows,
            "memory_bytes": int(df.memory_usage(deep=True).sum()),
        },
        "missing": missing,
        "missing_map": missing_map(df),
        "numeric": numeric,
        "categorical": categorical,
        "target": target_profile,
        "quality_flags": flags,
        "notes": [
            "Outliers are flagged with the IQR rule. A flagged value is unusual relative to the column's spread; "
            "it is a candidate for review, not proof of an error.",
        ],
    }
