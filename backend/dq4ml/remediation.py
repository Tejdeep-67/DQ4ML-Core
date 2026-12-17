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
        "iso_forest": {"label": "Isolation Forest treatment", "description": "Multivariate Isolation Forest detects anomalous training records and restores their extreme coordinates to inlier medians.",
                       "params": {"contamination": {"type": "float", "default": 0.10, "min": 0.01, "max": 0.45},
                                  "iqr_k": {"type": "float", "default": 1.5, "min": 0.5, "max": 5.0}}},
    },
    "duplicates": {
        "exact_dedup": {"label": "Exact duplicate removal", "description": "Identify and drop exact duplicate feature+target records in the training partition (keeping first occurrence)."},
        "near_dedup": {"label": "Near-duplicate & conflict consolidation", "description": "Drop exact duplicates, then cluster near-identical standardized feature vectors and retain one consensus record per cluster with majority-vote label.",
                       "params": {"distance_threshold": {"type": "float", "default": 0.18, "min": 0.01, "max": 1.0}}},
    },
    "mislabeled": {
        "conf_filter": {"label": "Out-of-fold confidence filtering", "description": "Stratified cross-validation inside the training partition identifies low-probability label disagreements and removes likely mislabeled rows.",
                        "params": {"prob_threshold": {"type": "float", "default": 0.30, "min": 0.05, "max": 0.50},
                                   "max_drop_fraction": {"type": "float", "default": 0.35, "min": 0.05, "max": 0.60}}},
        "model_relabel": {"label": "Cross-validated label correction", "description": "Stratified cross-validated ensemble inside the training partition relabels high-confidence label errors instead of discarding rows, preserving sample size.",
                          "params": {"confidence_threshold": {"type": "float", "default": 0.65, "min": 0.50, "max": 0.95}}},
    },
}

# Canonical Strategy 1 vs Strategy 2 pairs matching the research paper
PAPER_STRATEGIES = {
    "missing": ("median", "knn"),
    "outliers": ("iqr_cap", "iso_forest"),
    "duplicates": ("exact_dedup", "near_dedup"),
    "mislabeled": ("conf_filter", "model_relabel"),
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

def remediate_outliers(X, y, method, params, columns, task_type, seed=42):
    p = method_params("outliers", method, params)
    cols = [c for c in columns if c in X.columns]
    if not cols:
        raise DQError("Select at least one numeric column for outlier remediation.", code="no_columns")
    Xr = X.copy()
    if method == "iso_forest":
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler

        num_mat = X[cols].to_numpy(dtype=float, copy=True)
        # Temporary median fill for IF fitting only (never modifies non-anomalous cells)
        col_medians = np.nanmedian(num_mat, axis=0)
        col_medians = np.where(np.isfinite(col_medians), col_medians, 0.0)
        nan_r, nan_c = np.where(~np.isfinite(num_mat))
        num_filled = num_mat.copy()
        num_filled[nan_r, nan_c] = col_medians[nan_c]
        scaler = StandardScaler()
        Z = scaler.fit_transform(num_filled)
        cont = min(max(float(p["contamination"]), 0.01), 0.45)
        iso = IsolationForest(n_estimators=100, contamination=cont, random_state=int(seed))
        preds = iso.fit_predict(Z)
        anomaly_mask = preds == -1
        inlier_mask = ~anomaly_mask
        if inlier_mask.sum() < 5:
            inlier_mask = np.ones(len(X), dtype=bool)
        k = p["iqr_k"]
        per_col = []
        values_changed = 0
        for c in cols:
            x = X[c].to_numpy(dtype=float, copy=True)
            xin = x[inlier_mask]
            xin_fin = xin[np.isfinite(xin)]
            if xin_fin.size < 2:
                per_col.append({"column": c, "values_outside_fences": 0, "lower_fence": 0.0, "upper_fence": 0.0})
                continue
            q1, q3 = np.percentile(xin_fin, [25, 75])
            iqr = q3 - q1
            lo, hi = q1 - k * iqr, q3 + k * iqr
            inlier_med = float(np.median(xin_fin))
            p05, p95 = np.percentile(xin_fin, [5, 95])
            # Replace extreme out-of-fence cells anywhere OR anomalous-row extreme cells with inlier median
            cell_out = (x < lo) | (x > hi)
            cell_flag = cell_out | (anomaly_mask & ((x < p05 - 0.5 * iqr) | (x > p95 + 0.5 * iqr)))
            n_chg = int(cell_flag.sum())
            if n_chg > 0:
                x[cell_flag] = inlier_med
                Xr[c] = x
                values_changed += n_chg
            per_col.append({"column": c, "values_outside_fences": n_chg, "lower_fence": float(lo), "upper_fence": float(hi)})
        report = {
            "method": method,
            "label": CATALOG["outliers"][method]["label"],
            "params": p,
            "columns": cols,
            "per_column": per_col,
            "train_rows_before": int(len(X)),
            "train_rows_after": int(len(Xr)),
            "anomalous_rows_flagged": int(anomaly_mask.sum()),
            "values_outside_fences": int(values_changed),
            "values_changed": int(values_changed),
            "rows_removed": 0,
            "fences_fitted_on": "training partition only (inlier subset via Isolation Forest)",
        }
        return Xr, y.copy(), report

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


# ---------------------------------------------------------------- duplicates

def remediate_duplicates(X, y, method, params, num_cols, cat_cols, task_type, seed=42):
    """Deduplicate degraded training partition only."""
    p = method_params("duplicates", method, params)
    n0 = len(X)
    combined = X.copy().reset_index(drop=True)
    y_reset = y.reset_index(drop=True)
    combined["__dq4ml_target__"] = y_reset

    # Step 1 (both S1 and S2): remove exact duplicates
    exact_mask = combined.duplicated(keep="first").to_numpy()
    keep_exact = ~exact_mask
    exact_removed = int(exact_mask.sum())
    X1 = X.reset_index(drop=True).iloc[keep_exact].reset_index(drop=True)
    y1 = y_reset.iloc[keep_exact].reset_index(drop=True)

    if method == "exact_dedup":
        _check_train(X1, y1, task_type, "Exact duplicate removal")
        report = {
            "method": method,
            "label": CATALOG["duplicates"][method]["label"],
            "params": p,
            "train_rows_before": int(n0),
            "train_rows_after": int(len(X1)),
            "exact_duplicates_removed": exact_removed,
            "near_duplicates_removed": 0,
            "rows_removed": exact_removed,
            "rows_removed_pct": round(100.0 * exact_removed / n0, 3) if n0 else 0.0,
            "applied_to": "training partition only",
        }
        return X1, y1, report

    # Step 2 (S2: near_dedup): standardized feature similarity clustering + majority-label consensus
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    n1 = len(X1)
    near_removed = 0
    conflicts_resolved = 0
    if n1 >= 12 and (num_cols or cat_cols):
        blocks = []
        if num_cols:
            num_arr = X1[num_cols].to_numpy(dtype=float, copy=True)
            meds = np.nanmedian(num_arr, axis=0)
            meds = np.where(np.isfinite(meds), meds, 0.0)
            r_na, c_na = np.where(~np.isfinite(num_arr))
            num_arr[r_na, c_na] = meds[c_na]
            blocks.append(StandardScaler().fit_transform(num_arr))
        if cat_cols:
            cat_df = X1[cat_cols].fillna("__missing__").astype(str)
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            blocks.append(ohe.fit_transform(cat_df))
        Z = np.hstack(blocks) if len(blocks) > 1 else blocks[0]
        d = max(1, Z.shape[1])
        # Dimension-normalized Euclidean radius
        radius = float(p["distance_threshold"]) * float(np.sqrt(d))
        nn = NearestNeighbors(radius=radius, metric="euclidean")
        nn.fit(Z)
        neigh_lists = nn.radius_neighbors(Z, return_distance=False)

        # Union-Find to cluster near-duplicates cleanly
        parent = list(range(n1))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        for i, nbrs in enumerate(neigh_lists):
            for j in nbrs:
                if j > i:
                    union(i, int(j))

        clusters = {}
        for i in range(n1):
            r = find(i)
            clusters.setdefault(r, []).append(i)

        keep_indices = []
        new_labels = []
        y1_vals = y1.to_numpy()
        for members in clusters.values():
            if len(members) == 1:
                idx = members[0]
                keep_indices.append(idx)
                new_labels.append(y1_vals[idx])
            else:
                # Pick medoid closest to cluster centroid in standardized space
                subZ = Z[members]
                centroid = subZ.mean(axis=0)
                dists = np.linalg.norm(subZ - centroid, axis=1)
                medoid_idx = members[int(np.argmin(dists))]
                keep_indices.append(medoid_idx)
                if task_type == "classification":
                    lbls = [str(y1_vals[m]) for m in members]
                    if len(set(lbls)) > 1:
                        conflicts_resolved += 1
                    # Majority vote (ties broken by medoid's label)
                    counts = {}
                    for l in lbls:
                        counts[l] = counts.get(l, 0) + 1
                    best_l = max(counts.keys(), key=lambda l: (counts[l], l == str(y1_vals[medoid_idx])))
                    new_labels.append(best_l)
                else:
                    new_labels.append(float(np.mean([float(y1_vals[m]) for m in members])))

        X2 = X1.iloc[keep_indices].reset_index(drop=True)
        y2 = pd.Series(new_labels, name=y.name).reset_index(drop=True)
        # Safety check: if near-dedup over-merged, fall back cleanly to exact dedup
        if len(X2) >= 10 and (task_type != "classification" or y2.nunique() >= 2):
            near_removed = int(n1 - len(X2))
            X1, y1 = X2, y2

    _check_train(X1, y1, task_type, "Near-duplicate consolidation")
    total_removed = int(n0 - len(X1))
    report = {
        "method": method,
        "label": CATALOG["duplicates"][method]["label"],
        "params": p,
        "train_rows_before": int(n0),
        "train_rows_after": int(len(X1)),
        "exact_duplicates_removed": exact_removed,
        "near_duplicates_removed": near_removed,
        "label_conflicts_resolved": conflicts_resolved,
        "rows_removed": total_removed,
        "rows_removed_pct": round(100.0 * total_removed / n0, 3) if n0 else 0.0,
        "applied_to": "training partition only",
    }
    return X1, y1, report


# ---------------------------------------------------------------- mislabeled data

def _oof_label_probabilities(X, y, num_cols, cat_cols, seed=42):
    """Compute leak-free out-of-fold class probabilities strictly inside the training set."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    y_str = y.astype(str).reset_index(drop=True)
    classes = sorted(y_str.unique().tolist())
    n = len(y_str)
    counts = y_str.value_counts()
    min_c = int(counts.min())
    n_splits = max(2, min(5, min_c))
    if len(classes) < 2 or min_c < 2:
        raise DQError("Mislabeled-data remediation requires at least 2 samples per class in the training partition.",
                      code="too_few_rows")

    oof = np.zeros((n, len(classes)), dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    X_reset = X.reset_index(drop=True)

    # Fill any stray NaNs inside temporary copy for OOF model fitting
    X_work = X_reset.copy()
    for c in num_cols:
        if X_work[c].isna().any():
            med = float(X_work[c].median()) if X_work[c].notna().any() else 0.0
            X_work[c] = X_work[c].fillna(med)
    for c in cat_cols:
        if X_work[c].isna().any():
            X_work[c] = X_work[c].fillna("__missing__")

    for fold_i, (tr, va) in enumerate(skf.split(X_work, y_str)):
        transformers_lr = []
        transformers_rf = []
        if num_cols:
            transformers_lr.append(("num", StandardScaler(), list(num_cols)))
            transformers_rf.append(("num", "passthrough", list(num_cols)))
        if cat_cols:
            transformers_lr.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat_cols)))
            transformers_rf.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat_cols)))

        p_lr = Pipeline([
            ("pre", ColumnTransformer(transformers_lr, remainder="drop")),
            ("clf", LogisticRegression(max_iter=500, C=1.0, random_state=int(seed) + fold_i)),
        ])
        p_rf = Pipeline([
            ("pre", ColumnTransformer(transformers_rf, remainder="drop")),
            ("clf", RandomForestClassifier(n_estimators=60, max_depth=10, min_samples_leaf=2, random_state=int(seed) + fold_i)),
        ])
        X_tr_f, y_tr_f = X_work.iloc[tr], y_str.iloc[tr]
        X_va_f = X_work.iloc[va]

        p_lr.fit(X_tr_f, y_tr_f)
        p_rf.fit(X_tr_f, y_tr_f)

        prob_lr = p_lr.predict_proba(X_va_f)
        prob_rf = p_rf.predict_proba(X_va_f)

        # Align probabilities to global `classes` order
        aligned = np.zeros((len(va), len(classes)), dtype=float)
        for est, pr in ((p_lr, prob_lr), (p_rf, prob_rf)):
            est_cls = [str(c) for c in est.named_steps["clf"].classes_]
            for j, c in enumerate(est_cls):
                if c in classes:
                    aligned[:, classes.index(c)] += 0.5 * pr[:, j]
        oof[va] = aligned

    return classes, oof


def remediate_mislabeled(X, y, method, params, num_cols, cat_cols, task_type, seed=42):
    """Detect and filter or correct mislabeled training rows using out-of-fold probabilities."""
    if task_type != "classification":
        raise DQError("Mislabeled-data remediation only applies to classification targets.", code="bad_issue")
    p = method_params("mislabeled", method, params)
    n0 = len(X)
    y_str = y.astype(str).reset_index(drop=True)
    X_reset = X.reset_index(drop=True)

    classes, oof = _oof_label_probabilities(X_reset, y_str, num_cols, cat_cols, seed=seed)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    given_idx = np.array([cls_to_idx[c] for c in y_str], dtype=int)
    p_given = oof[np.arange(n0), given_idx]
    pred_idx = np.argmax(oof, axis=1)
    p_max = oof[np.arange(n0), pred_idx]
    disagree = pred_idx != given_idx

    if method == "conf_filter":
        thr = float(p["prob_threshold"])
        max_drop = int(np.floor(float(p["max_drop_fraction"]) * n0))
        suspects = np.flatnonzero(disagree & (p_given < thr))
        # Sort suspects by lowest given-label probability first
        if len(suspects) > max_drop:
            order = np.argsort(p_given[suspects])
            suspects = suspects[order[:max_drop]]
        keep_mask = np.ones(n0, dtype=bool)
        keep_mask[suspects] = False
        # Ensure every class retains at least 2 samples
        for c in classes:
            c_idx = np.flatnonzero((y_str == c).to_numpy())
            if keep_mask[c_idx].sum() < 2 and len(c_idx) >= 2:
                best_c = c_idx[np.argsort(-p_given[c_idx])[:2]]
                keep_mask[best_c] = True

        Xr = X_reset.iloc[keep_mask].reset_index(drop=True)
        yr = y_str.iloc[keep_mask].reset_index(drop=True)
        _check_train(Xr, yr, task_type, "Out-of-fold confidence filtering")
        dropped = int(n0 - len(Xr))
        report = {
            "method": method,
            "label": CATALOG["mislabeled"][method]["label"],
            "params": p,
            "train_rows_before": int(n0),
            "train_rows_after": int(len(Xr)),
            "rows_removed": dropped,
            "rows_removed_pct": round(100.0 * dropped / n0, 3) if n0 else 0.0,
            "rows_relabeled": 0,
            "applied_to": "training partition only (out-of-fold cross-validation)",
        }
        return Xr, yr, report

    # Strategy 2: model_relabel (correct high-confidence mislabeled training records in place)
    conf_thr = float(p["confidence_threshold"])
    y_new = y_str.to_numpy(copy=True)
    to_fix = np.flatnonzero(disagree & (p_max >= conf_thr))
    relabeled = 0
    for idx in to_fix:
        orig = y_new[idx]
        # Never eliminate the last 2 samples of any class
        if int((y_new == orig).sum()) <= 2:
            continue
        y_new[idx] = classes[int(pred_idx[idx])]
        relabeled += 1

    yr = pd.Series(y_new, name=y.name).reset_index(drop=True)
    _check_train(X_reset, yr, task_type, "Cross-validated label correction")
    report = {
        "method": method,
        "label": CATALOG["mislabeled"][method]["label"],
        "params": p,
        "train_rows_before": int(n0),
        "train_rows_after": int(n0),
        "rows_removed": 0,
        "rows_relabeled": int(relabeled),
        "rows_relabeled_pct": round(100.0 * relabeled / n0, 3) if n0 else 0.0,
        "applied_to": "training partition only (out-of-fold cross-validation)",
    }
    return X_reset.copy(), yr, report
