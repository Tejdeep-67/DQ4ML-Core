"""Remediation engine.

Every technique is fitted on the TRAINING partition only (the corrupted
training data in a controlled experiment). Nothing here ever sees the test
partition. Each function returns the remediated training data and a report
of what changed.
"""
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer

from .errors import DQError

CATALOG = {
    "missing": {
        "mean": {"label": "Mean imputation", "description": "Numeric columns: training mean. Categorical columns fall back to the mode (a mean is undefined for categories)."},
        "median": {"label": "Median imputation", "description": "Numeric columns: training median. Categorical columns fall back to the mode."},
        "mode": {"label": "Mode imputation", "description": "Most frequent training value for every column (numeric and categorical)."},
        "knn": {"label": "KNN imputation", "description": "K-nearest-neighbour imputation on standardised numeric + one-hot categorical features; categories are recovered from the imputed one-hot block.",
                "params": {"k": {"type": "int", "default": 5, "min": 1, "max": 50}}},
        "drop_rows": {"label": "Row deletion", "description": "Remove training rows that contain any missing value.",
                      "params": {"max_drop_fraction": {"type": "float", "default": 0.5, "min": 0.05, "max": 0.95}}},
        "drop_columns": {"label": "Column deletion", "description": "Remove columns whose missing share is above the threshold; remaining incomplete rows are removed.",
                         "params": {"column_threshold": {"type": "float", "default": 0.05, "min": 0.0, "max": 0.9},
                                    "max_drop_fraction": {"type": "float", "default": 0.5, "min": 0.05, "max": 0.95}}},
    },
    "imbalance": {
        "random_oversample": {"label": "Random oversampling", "description": "Duplicate random training rows of the minority class(es) until classes are balanced."},
        "random_undersample": {"label": "Random undersampling", "description": "Remove random training rows of the majority class(es) until classes are balanced."},
        "smote": {"label": "SMOTE", "description": "Synthetic minority oversampling (SMOTE-NC when categorical features exist). Neighbours are found on standardised numeric features.",
                  "params": {"k": {"type": "int", "default": 5, "min": 1, "max": 20}}},
    },
    "outliers": {
        "iqr_remove": {"label": "IQR removal", "description": "Remove training rows with a value outside the IQR fences in any selected column.",
                       "params": {"iqr_k": {"type": "float", "default": 1.5, "min": 0.5, "max": 5.0},
                                  "max_drop_fraction": {"type": "float", "default": 0.3, "min": 0.05, "max": 0.9}}},
        "iqr_cap": {"label": "IQR capping (winsorisation)", "description": "Clip values outside the IQR fences to the fence value.",
                    "params": {"iqr_k": {"type": "float", "default": 1.5, "min": 0.5, "max": 5.0}}},
        "median_replace": {"label": "Median replacement", "description": "Replace values outside the IQR fences with the column's training median.",
                           "params": {"iqr_k": {"type": "float", "default": 1.5, "min": 0.5, "max": 5.0}}},
    },
}


def method_params(issue: str, method: str, params: dict | None) -> dict:
    spec = CATALOG.get(issue, {}).get(method)
    if spec is None:
        raise DQError(f"'{method}' is not a remediation technique for {issue}.", code="bad_remediation")
    params = dict(params or {})
    out = {}
    for name, p in spec.get("params", {}).items():
        v = params.get(name, p["default"])
        try:
            v = int(v) if p["type"] == "int" else float(v)
        except (TypeError, ValueError):
            raise DQError(f"Parameter '{name}' must be a number.", code="bad_param")
        if not (p["min"] <= v <= p["max"]):
            raise DQError(f"Parameter '{name}' must be between {p['min']} and {p['max']}.", code="bad_param")
        out[name] = v
    return out


def _check_train(X, y, task_type, what):
    if len(X) < 10:
        raise DQError(f"{what} would leave only {len(X)} training rows; at least 10 are needed.", code="too_few_rows")
    if task_type == "classification" and y.nunique() < 2:
        raise DQError(f"{what} would leave a single class in the training data.", code="single_class")


# ---------------------------------------------------------------- missing values

def _simple_impute(X, num_cols, cat_cols, num_strategy):
    Xr = X.copy()
    fills = {}
    if num_cols:
        imp = SimpleImputer(strategy=num_strategy)
        Xr[num_cols] = imp.fit_transform(X[num_cols])
        fills.update({c: float(v) for c, v in zip(num_cols, imp.statistics_)})
    if cat_cols:
        imp = SimpleImputer(strategy="most_frequent")
        Xr[cat_cols] = imp.fit_transform(X[cat_cols].astype(object))
        fills.update({c: str(v) for c, v in zip(cat_cols, imp.statistics_)})
    return Xr, fills


def _knn_impute(X, num_cols, cat_cols, k):
    parts, blocks = [], []
    if num_cols:
        num = X[num_cols].to_numpy(dtype=float)
        mu = np.nanmean(num, axis=0)
        sd = np.nanstd(num, axis=0)
        sd[~np.isfinite(sd) | (sd == 0)] = 1.0
        parts.append((num - mu) / sd)
    for c in cat_cols:
        col = X[c]
        cats = sorted(col.dropna().astype(str).unique())
        oh = np.zeros((len(X), len(cats)))
        present = col.notna().to_numpy()
        lookup = {v: i for i, v in enumerate(cats)}
        for r in np.flatnonzero(present):
            oh[r, lookup[str(col.iloc[r])]] = 1.0
        oh[~present, :] = np.nan
        blocks.append((c, cats))
        parts.append(oh)
    M = np.hstack(parts)
    imputed = KNNImputer(n_neighbors=min(k, max(1, len(X) - 1))).fit_transform(M)
    Xr = X.copy()
    pos = 0
    if num_cols:
        Xr[num_cols] = imputed[:, : len(num_cols)] * sd + mu
        pos = len(num_cols)
    for c, cats in blocks:
        blk = imputed[:, pos: pos + len(cats)]
        pos += len(cats)
        missing = X[c].isna().to_numpy()
        if missing.any():
            vals = np.array(cats, dtype=object)[np.argmax(blk[missing], axis=1)]
            Xr.loc[missing, c] = vals
    return Xr


def remediate_missing(X, y, method, params, num_cols, cat_cols, task_type):
    p = method_params("missing", method, params)
    before = X.isna().sum()
    cells_before = int(before.sum())
    if cells_before == 0:
        return X.copy(), y.copy(), {"method": method, "params": p, "cells_imputed": 0, "rows_removed": 0,
                                     "note": "The training data had no missing values, so nothing was changed."}
    num_cols = [c for c in num_cols if c in X.columns]
    cat_cols = [c for c in cat_cols if c in X.columns]
    report = {"method": method, "label": CATALOG["missing"][method]["label"], "params": p,
              "missing_cells_before": cells_before, "train_rows_before": int(len(X))}
    dropped_cols = []
    if method in ("mean", "median"):
        Xr, fills = _simple_impute(X, num_cols, cat_cols, method)
        yr = y.copy()
        report["fill_values"] = {k: v for k, v in list(fills.items())[:30]}
        if cat_cols:
            report["note"] = f"{len(cat_cols)} categorical column(s) were filled with their mode because a {method} is not defined for categories."
    elif method == "mode":
        Xr = X.copy()
        imp = SimpleImputer(strategy="most_frequent")
        cols = num_cols + cat_cols
        Xr[cols] = pd.DataFrame(imp.fit_transform(X[cols].astype(object)), columns=cols, index=X.index)
        for c in num_cols:
            Xr[c] = Xr[c].astype(float)
        yr = y.copy()
        report["fill_values"] = {c: (float(v) if c in num_cols else str(v)) for c, v in list(zip(cols, imp.statistics_))[:30]}
    elif method == "knn":
        Xr = _knn_impute(X, num_cols, cat_cols, p["k"])
        yr = y.copy()
    elif method == "drop_rows":
        keep = ~X.isna().any(axis=1)
        frac = 1 - keep.mean()
        if frac > p["max_drop_fraction"]:
            raise DQError(
                f"Row deletion would remove {frac:.1%} of the training rows, above the {p['max_drop_fraction']:.0%} safety limit. "
                "Raise the limit explicitly or choose an imputation method.",
                code="too_much_deletion",
            )
        Xr, yr = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
        _check_train(Xr, yr, task_type, "Row deletion")
    elif method == "drop_columns":
        miss = X.isna().mean()
        dropped_cols = [c for c in X.columns if miss[c] > p["column_threshold"]]
        if len(dropped_cols) == X.shape[1]:
            raise DQError("Column deletion would remove every feature column. Raise the column threshold or use imputation.",
                          code="too_much_deletion")
        Xk = X.drop(columns=dropped_cols)
        keep = ~Xk.isna().any(axis=1)
        frac = 1 - keep.mean()
        if frac > p["max_drop_fraction"]:
            raise DQError(
                f"After removing {len(dropped_cols)} column(s), the remaining incomplete rows are {frac:.1%} of the training data, "
                f"above the {p['max_drop_fraction']:.0%} limit.",
                code="too_much_deletion",
            )
        Xr, yr = Xk[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
        _check_train(Xr, yr, task_type, "Column deletion")
    else:
        raise DQError(f"Unknown missing-value method '{method}'.", code="bad_remediation")

    report.update({
        "missing_cells_after": int(Xr.isna().sum().sum()),
        "cells_imputed": int(cells_before - Xr.isna().sum().sum()) if method in ("mean", "median", "mode", "knn") else 0,
        "rows_removed": int(len(X) - len(Xr)),
        "rows_removed_pct": round(100.0 * (len(X) - len(Xr)) / len(X), 3),
        "columns_removed": dropped_cols,
        "train_rows_after": int(len(Xr)),
        "per_column": [{"column": c, "missing_before": int(before[c]),
                        "missing_after": int(Xr[c].isna().sum()) if c in Xr.columns else None}
                       for c in X.columns if before[c] > 0][:50],
    })
    return Xr, yr, report


# ---------------------------------------------------------------- class imbalance

def remediate_imbalance(X, y, method, params, num_cols, cat_cols, seed):
    p = method_params("imbalance", method, params)
    from imblearn.over_sampling import SMOTE, SMOTENC, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler

    counts = y.value_counts()
    report = {"method": method, "label": CATALOG["imbalance"][method]["label"], "params": p,
              "distribution_before": {str(k): int(v) for k, v in counts.items()},
              "train_rows_before": int(len(X))}
    cols = list(X.columns)
    if method == "random_oversample":
        Xr, yr = RandomOverSampler(random_state=seed).fit_resample(X, y)
    elif method == "random_undersample":
        Xr, yr = RandomUnderSampler(random_state=seed).fit_resample(X, y)
    elif method == "smote":
        min_count = int(counts.min())
        if min_count < 2:
            raise DQError("SMOTE needs at least 2 training rows in every class.", code="smote_too_few")
        k = min(p["k"], min_count - 1)
        if k < p["k"]:
            report["note"] = f"k_neighbors was reduced from {p['k']} to {k} because the smallest class has only {min_count} training rows."
        report["k_neighbors_used"] = k
        num = [c for c in num_cols if c in cols]
        cat = [c for c in cat_cols if c in cols]
        Xs = X.copy()
        mu = sd = None
        if num:
            mu = Xs[num].mean()
            sd = Xs[num].std(ddof=0).replace(0, 1.0).fillna(1.0)
            Xs[num] = (Xs[num] - mu) / sd
        if cat:
            Xs[cat] = Xs[cat].astype(str)
            sampler = SMOTENC(categorical_features=[cols.index(c) for c in cat], k_neighbors=k, random_state=seed)
            report["variant"] = "SMOTE-NC"
        else:
            sampler = SMOTE(k_neighbors=k, random_state=seed)
            report["variant"] = "SMOTE"
        Xr, yr = sampler.fit_resample(Xs, y)
        if num:
            Xr[num] = Xr[num] * sd + mu
    else:
        raise DQError(f"Unknown imbalance method '{method}'.", code="bad_remediation")
    Xr = pd.DataFrame(Xr, columns=cols).reset_index(drop=True)
    for c in num_cols:
        if c in Xr.columns:
            Xr[c] = Xr[c].astype(float)
    yr = pd.Series(yr).reset_index(drop=True).astype(str)
    after = yr.value_counts()
    report.update({
        "distribution_after": {str(k): int(after.get(k, 0)) for k in counts.index},
        "train_rows_after": int(len(Xr)),
        "rows_added": int(max(len(Xr) - len(X), 0)),
        "rows_removed": int(max(len(X) - len(Xr), 0)),
        "applied_to": "training partition only (after the train/test split)",
    })
    return Xr, yr, report


# ---------------------------------------------------------------- outliers

def remediate_outliers(X, y, method, params, columns, task_type):
    p = method_params("outliers", method, params)
    cols = [c for c in columns if c in X.columns]
    if not cols:
        raise DQError("Select at least one numeric column for outlier remediation.", code="no_columns")
    Xr = X.copy()
    k = p["iqr_k"]
    per_col, bounds = [], {}
    out_mask_any = np.zeros(len(X), dtype=bool)
    for c in cols:
        x = X[c].to_numpy(dtype=float)
        q1, q3 = np.nanpercentile(x, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        mask = (x < lo) | (x > hi)
        bounds[c] = {"lower": float(lo), "upper": float(hi), "median": float(np.nanmedian(x))}
        out_mask_any |= mask
        per_col.append({"column": c, "values_outside_fences": int(mask.sum()), "lower_fence": float(lo), "upper_fence": float(hi)})
        if method == "iqr_cap":
            Xr[c] = np.clip(x, lo, hi)
        elif method == "median_replace":
            xr = x.copy()
            xr[mask] = np.nanmedian(x)
            Xr[c] = xr
    report = {"method": method, "label": CATALOG["outliers"][method]["label"], "params": p,
              "columns": cols, "per_column": per_col, "train_rows_before": int(len(X)),
              "values_outside_fences": int(sum(pc["values_outside_fences"] for pc in per_col)),
              "fences_fitted_on": "training partition only"}
    yr = y.copy()
    if method == "iqr_remove":
        frac = out_mask_any.mean()
        if frac > p["max_drop_fraction"]:
            raise DQError(
                f"IQR removal would delete {frac:.1%} of the training rows, above the {p['max_drop_fraction']:.0%} safety limit. "
                "Use capping or median replacement, or raise the limit explicitly.",
                code="too_much_deletion",
            )
        Xr, yr = X[~out_mask_any].reset_index(drop=True), y[~out_mask_any].reset_index(drop=True)
        _check_train(Xr, yr, task_type, "IQR removal")
        report["rows_removed"] = int(out_mask_any.sum())
        report["rows_removed_pct"] = round(100.0 * out_mask_any.mean(), 3)
        report["values_changed"] = 0
    else:
        report["rows_removed"] = 0
        report["values_changed"] = report["values_outside_fences"]
    report["train_rows_after"] = int(len(Xr))
    return Xr, yr, report
