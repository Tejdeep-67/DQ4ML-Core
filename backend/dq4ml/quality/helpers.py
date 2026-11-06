"""Small numeric helpers shared by the checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Strings that data providers use for "no value" without leaving the cell empty.
# STRONG tokens are almost never a real category; WEAK ones ("none", "unknown") often are one
# (e.g. credit_g.other_parties = "none"), so they are reported as notes and cost no score.
STRONG_MISSING_TOKENS = frozenset({
    "", "?", "na", "n/a", "nan", "null", "-", "--", "#n/a", "#na", "not available", "not applicable", "n.a.", "n.a", "<na>",
})
WEAK_MISSING_TOKENS = frozenset({"none", "nil", "unknown", "undefined", "missing"})
MISSING_TOKENS = STRONG_MISSING_TOKENS | WEAK_MISSING_TOKENS


def sat(x: float, full_at: float) -> float:
    """Linear penalty that reaches 1 when ``x >= full_at``."""
    if full_at <= 0:
        return 1.0
    return float(min(1.0, max(0.0, x / full_at)))


def is_numeric_series(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def infer_task(y: pd.Series, max_classes: int = 20) -> str:
    """classification for strings / booleans / integers with few distinct values."""
    yy = y.dropna()
    if yy.empty:
        return "classification"
    if not pd.api.types.is_numeric_dtype(yy) or pd.api.types.is_bool_dtype(yy):
        return "classification"
    nun = yy.nunique()
    if pd.api.types.is_integer_dtype(yy) and nun <= max_classes:
        return "classification"
    if nun <= 2:
        return "classification"
    if np.allclose(yy.to_numpy(dtype=float) % 1, 0) and nun <= min(max_classes, max(2, len(yy) // 20)):
        return "classification"
    return "regression"


def mad_z(x: np.ndarray) -> np.ndarray:
    """Robust z-score from the median absolute deviation (Iglewicz & Hoaglin, 1993):
    0.6745 * (x - median) / MAD. Falls back to the mean absolute deviation when MAD is 0."""
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad > 0:
        return 0.6745 * (x - med) / mad
    meanad = np.nanmean(np.abs(x - med))
    if meanad > 0:
        return (x - med) / (1.2533 * meanad)
    return np.zeros_like(x, dtype=float)


def encode_features(df: pd.DataFrame, max_levels: int = 50) -> pd.DataFrame:
    """Numeric matrix for model-based checks: numerics as they are (NaN kept - the tree models
    used here accept it), low-cardinality categoricals ordinal-encoded, rare levels pooled,
    high-cardinality text dropped."""
    cols = {}
    for c in df.columns:
        s = df[c]
        if is_numeric_series(s):
            cols[c] = s.astype(float)
        elif pd.api.types.is_bool_dtype(s):
            cols[c] = s.astype(float)
        else:
            ss = s.astype("object").where(s.notna(), None)
            vc = ss.dropna().astype(str).value_counts()
            if vc.size > max_levels or vc.size == 0:
                if vc.size > max_levels:
                    top = set(vc.index[: max_levels - 1])
                    ss = ss.map(lambda v: v if v is None or str(v) in top else "__other__")
                    vc = ss.dropna().astype(str).value_counts()
                else:
                    continue
            codes = {k: i for i, k in enumerate(vc.index)}
            cols[c] = ss.map(lambda v: np.nan if v is None else float(codes.get(str(v), np.nan))).astype(float)
    return pd.DataFrame(cols, index=df.index)
