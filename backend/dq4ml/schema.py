"""Column type inference, user overrides and target / task validation."""
import re

import numpy as np
import pandas as pd

from .errors import DQError
from .limits import SERVER_LIMITS

ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|guid|^index$|^row ?(id|num|number)$|^unnamed)", re.I)
TYPES = ("numeric", "categorical")
ROLES = ("feature", "identifier", "constant", "excluded")


def _numeric_parse_ratio(s: pd.Series) -> float:
    nonnull = s.dropna()
    if nonnull.empty:
        return 0.0
    parsed = pd.to_numeric(nonnull.astype(str).str.replace(",", "", regex=False), errors="coerce")
    return float(parsed.notna().mean())


def infer_column(name: str, s: pd.Series) -> dict:
    n = len(s)
    nonnull = s.dropna()
    n_missing = int(n - len(nonnull))
    n_unique = int(nonnull.nunique())
    info = {
        "name": name,
        "pandas_dtype": str(s.dtype),
        "missing": n_missing,
        "missing_pct": round(100.0 * n_missing / n, 3) if n else 0.0,
        "unique": n_unique,
        "examples": [str(v) for v in nonnull.astype(str).unique()[:5]],
        "notes": [],
    }
    is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if not is_num and s.dtype == object and _numeric_parse_ratio(s) >= 0.95:
        is_num = True
        info["notes"].append("stored as text but at least 95% of values are numbers; treated as numeric")
    if pd.api.types.is_bool_dtype(s):
        info["notes"].append("boolean values treated as categories")
    info["type"] = "numeric" if is_num else "categorical"

    role = "feature"
    if n_unique <= 1:
        role = "constant"
        info["notes"].append("only one distinct value; carries no information")
    elif ID_NAME.search(name) and n_unique >= 0.9 * len(nonnull):
        role = "identifier"
        info["notes"].append("looks like an identifier (name and nearly all values unique)")
    elif not is_num and len(nonnull) >= 50 and n_unique >= 0.95 * len(nonnull):
        role = "identifier"
        info["notes"].append("text column where almost every value is unique; probably an identifier or free text")
    elif is_num and pd.api.types.is_integer_dtype(s) and n_unique == len(nonnull) and len(nonnull) >= 50:
        diffs = np.diff(nonnull.to_numpy())
        if len(diffs) and (np.all(diffs == 1) or np.all(diffs == -1)):
            role = "identifier"
            info["notes"].append("strictly consecutive integers; looks like a row index")
    if info["missing_pct"] >= 60 and role == "feature":
        info["notes"].append("more than 60% of values are missing")
    info["role"] = role
    info["inferred_type"] = info["type"]
    info["inferred_role"] = role
    return info


def infer_schema(df: pd.DataFrame) -> list:
    return [infer_column(c, df[c]) for c in df.columns]


def apply_overrides(schema: list, overrides: dict | None) -> list:
    """Return a new schema with user overrides applied. overrides = {col: {type?, role?}}."""
    overrides = overrides or {}
    names = {c["name"] for c in schema}
    for col in overrides:
        if col not in names:
            raise DQError(f"Override refers to unknown column '{col}'.", code="unknown_column")
    out = []
    for c in schema:
        c = dict(c)
        ov = overrides.get(c["name"]) or {}
        if "type" in ov and ov["type"] is not None:
            if ov["type"] not in TYPES:
                raise DQError(f"Type for '{c['name']}' must be numeric or categorical.", code="bad_override")
            c["type"] = ov["type"]
        if "role" in ov and ov["role"] is not None:
            if ov["role"] not in ("feature", "excluded"):
                raise DQError(f"Role for '{c['name']}' must be 'feature' or 'excluded'.", code="bad_override")
            c["role"] = ov["role"]
        c["overridden"] = c["type"] != c.get("inferred_type") or c["role"] != c.get("inferred_role")
        out.append(c)
    return out


def coerce_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype("string").str.replace(",", "", regex=False), errors="coerce").astype(float)


def _label(v):
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def suggest_task(y: pd.Series) -> str:
    nonnull = y.dropna()
    if pd.api.types.is_numeric_dtype(nonnull) and not pd.api.types.is_bool_dtype(nonnull):
        n_unique = nonnull.nunique()
        all_int = bool(np.all(np.mod(nonnull.to_numpy(dtype=float), 1) == 0))
        if n_unique > 20 or (not all_int and n_unique > 10):
            return "regression"
    return "classification"


def analyze_target(df: pd.DataFrame, schema: list, target: str, task_type: str | None = None, limits=SERVER_LIMITS) -> dict:
    if target not in df.columns:
        raise DQError(f"Target column '{target}' does not exist.", code="unknown_column")
    col = next(c for c in schema if c["name"] == target)
    y = df[target]
    n_missing = int(y.isna().sum())
    suggested = suggest_task(y)
    task = task_type or suggested
    if task not in ("classification", "regression"):
        raise DQError("Task type must be 'classification' or 'regression'.", code="bad_task")
    out = {"target": target, "suggested_task": suggested, "task_type": task, "missing_target_rows": n_missing, "messages": [], "valid": True}
    if col["role"] in ("identifier", "constant"):
        out["valid"] = False
        out["messages"].append(f"'{target}' looks like {'an identifier' if col['role']=='identifier' else 'a constant column'} and cannot be a target.")
        return out
    y = y.dropna()
    if task == "classification":
        labels = y.map(_label)
        counts = labels.value_counts()
        out["classes"] = [{"label": k, "count": int(v)} for k, v in counts.items()]
        if len(counts) < 2:
            out["valid"] = False
            out["messages"].append("Classification needs at least two classes in the target.")
        elif len(counts) > limits.max_classes:
            out["valid"] = False
            out["messages"].append(
                f"The target has {len(counts)} distinct values. That is too many classes; "
                "if it is a continuous quantity choose regression instead."
            )
        else:
            rare = [k for k, v in counts.items() if v < 2]
            if rare:
                out["valid"] = False
                out["messages"].append(
                    "Every class needs at least 2 rows for a stratified train/test split. "
                    f"Classes with a single row: {', '.join(rare[:10])}."
                )
            if suggested == "regression":
                out["messages"].append("The target looks continuous; regression may be more appropriate.")
    else:
        yn = coerce_numeric(y)
        if yn.notna().mean() < 0.95:
            out["valid"] = False
            out["messages"].append("Regression needs a numeric target; this column is mostly non-numeric.")
        elif yn.nunique() < 5:
            out["valid"] = False
            out["messages"].append("The target has fewer than 5 distinct values; use classification instead.")
        else:
            out["target_stats"] = {"min": float(yn.min()), "max": float(yn.max()), "mean": float(yn.mean()), "std": float(yn.std())}
    if n_missing:
        out["messages"].append(f"{n_missing} row(s) with a missing target will be dropped before the experiment.")
    return out


def prepare_xy(df: pd.DataFrame, schema: list, target: str, task_type: str):
    """Build the feature frame X and target y from the original data and the effective schema.

    The original DataFrame is never modified. Returns (X, y, info).
    """
    work = df.copy()
    n0 = len(work)
    work = work[work[target].notna()]
    dropped_target = n0 - len(work)

    numeric, categorical, excluded = [], [], []
    for c in schema:
        name = c["name"]
        if name == target:
            continue
        if c["role"] != "feature":
            excluded.append({"name": name, "reason": c["role"]})
            continue
        (numeric if c["type"] == "numeric" else categorical).append(name)
    if not numeric and not categorical:
        raise DQError("No feature columns are left after excluding identifiers and constant columns.", code="no_features")

    X = pd.DataFrame(index=work.index)
    for name in numeric:
        X[name] = coerce_numeric(work[name])
    for name in categorical:
        X[name] = work[name].map(lambda v: None if pd.isna(v) else _label(v)).astype(object)
    # a numeric override can make a column entirely missing
    all_missing = [c for c in X.columns if X[c].isna().all()]
    if all_missing:
        raise DQError(f"These feature columns are entirely missing: {', '.join(all_missing)}. Exclude them first.", code="empty_feature")

    if task_type == "classification":
        y = work[target].map(_label).astype(str)
    else:
        y = coerce_numeric(work[target])
        bad = y.isna()
        if bad.any():
            X, y = X[~bad], y[~bad]
            dropped_target += int(bad.sum())
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    info = {
        "rows_original": int(n0),
        "rows_used": int(len(X)),
        "rows_dropped_missing_target": int(dropped_target),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "excluded_columns": excluded,
        "natural_missing_cells": int(X.isna().sum().sum()),
    }
    return X, y, info
