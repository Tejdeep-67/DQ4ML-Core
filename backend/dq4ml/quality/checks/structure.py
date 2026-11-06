"""Checks that need only the table itself: missing values, duplicates, types, outliers."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..core import Check, Context, Issue, check, rows_of
from ..helpers import MISSING_TOKENS, STRONG_MISSING_TOKENS, is_numeric_series, mad_z, sat

SENTINELS = (-999999.0, -99999.0, -9999.0, -999.0, 999.0, 9999.0, 99999.0, 999999.0)


def col_penalty(n_cols: int, weight: float = 0.5) -> float:
    """Penalty for one affected column: it costs more when there are few columns."""
    return float(min(0.25, weight / max(n_cols, 1)))


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%" if x >= 0.001 else f"{100 * x:.2f}%"


@check("missing_values", dimension="completeness",
       description="Empty cells per column and per row; empty or mostly-empty columns and rows.")
def missing_values(ctx: Context):
    df = ctx.df
    n, p = df.shape
    if n == 0 or p == 0:
        return []
    miss = df.isna()
    per_col = miss.mean()
    cells = float(miss.to_numpy().mean())
    out: list[Issue] = []
    warn_at = ctx.param("missing_values", "warn_at", 0.05)
    err_at = ctx.param("missing_values", "error_at", 0.5)
    if cells > 0:
        for c, frac in per_col.items():
            if frac <= 0:
                continue
            sev = "error" if frac >= err_at else "warning" if frac >= warn_at else "info"
            cnt = int(miss[c].sum())
            msg = f"{_pct(frac)} of values are missing ({cnt} of {n})"
            if c == ctx.target:
                sev = "error"
                msg = f"target column has {_pct(frac)} missing values ({cnt} of {n}); those rows cannot be used for training"
            out.append(Issue("missing_values", "completeness", sev, msg, column=str(c), count=cnt, fraction=frac,
                             penalty=0.1 if frac >= err_at else 0.0, rows=rows_of(miss[c]),
                             details={"kind": "column"}))
        sev = "error" if cells >= 0.2 else "warning" if cells >= warn_at else "info"
        out.append(Issue("missing_values", "completeness", sev,
                         f"{_pct(cells)} of all cells are missing; {int((per_col > 0).sum())} of {p} columns have gaps",
                         count=int(miss.to_numpy().sum()), fraction=cells, penalty=sat(cells, 0.25),
                         details={"kind": "dataset", "columns_with_missing": int((per_col > 0).sum())}))
    sparse = miss.mean(axis=1) >= 0.5
    if sparse.any() and p > 1:
        out.append(Issue("missing_values", "completeness", "warning",
                         f"{int(sparse.sum())} rows ({_pct(sparse.mean())}) are at least half empty",
                         count=int(sparse.sum()), fraction=float(sparse.mean()), penalty=sat(float(sparse.mean()), 0.25) * 0.5,
                         rows=rows_of(sparse), details={"kind": "rows"}))
    return out


def _sentinel_hits(x: pd.Series):
    """Round extreme numbers (-999, 9999, ...) that sit far outside the range of all other values."""
    hits = []
    for v in SENTINELS:
        k = int((x == v).sum())
        if k < max(3, 0.005 * len(x)):
            continue
        rest = x[x != v]
        if len(rest) < 10:
            continue
        lo, hi = float(rest.min()), float(rest.max())
        span = max(hi - lo, 1.0)
        if v > hi + 2 * span or v < lo - 2 * span:
            hits.append((v, k))
    return hits


@check("disguised_missing", dimension="completeness",
       description="Placeholders that mean 'no value' but are not empty cells: '?', 'N/A', 'null', '-', -999, 99999, ...")
def disguised_missing(ctx: Context):
    df = ctx.df
    n = len(df)
    out: list[Issue] = []
    strong_total = 0
    for c in df.columns:
        s = df[c]
        if is_numeric_series(s):
            x = s.dropna()
            if len(x) < 20:
                continue
            hits = _sentinel_hits(x)
            if hits:
                v, k = max(hits, key=lambda t: t[1])
                strong_total += k
                out.append(Issue("disguised_missing", "completeness", "warning",
                                 f"{k} values equal {v:g}, far outside the other values and a typical placeholder for 'no value'",
                                 column=str(c), count=k, fraction=k / n, penalty=0.0,
                                 rows=rows_of((s == v).to_numpy()), details={"placeholder": v}))
        else:
            norm = s.astype(str).str.strip().str.lower()
            present = s.notna()
            strong = (present & norm.isin(STRONG_MISSING_TOKENS)).to_numpy()
            weak = (present & norm.isin(MISSING_TOKENS - STRONG_MISSING_TOKENS)).to_numpy()
            k_s, k_w = int(strong.sum()), int(weak.sum())
            if k_s + k_w == 0:
                continue
            strong_total += k_s
            toks = norm[strong | weak].value_counts().head(5).to_dict()
            if k_s:
                msg = f"{k_s + k_w} values are placeholders for 'no value' ({', '.join(repr(t) for t in toks)})"
                sev = "warning" if k_s / n >= 0.01 else "info"
            else:
                msg = f"{k_w} values read {', '.join(repr(t) for t in toks)}; check whether they mean 'no value' or are a real category"
                sev = "info"
            out.append(Issue("disguised_missing", "completeness", sev, msg, column=str(c), count=k_s + k_w, fraction=(k_s + k_w) / n,
                             penalty=0.0, rows=rows_of(strong | weak), details={"tokens": toks, "strong": k_s, "weak": k_w}))
    if strong_total:
        frac = strong_total / max(1, df.size)
        out.append(Issue("disguised_missing", "completeness", "warning" if frac >= 0.01 else "info",
                         f"{strong_total} cells ({_pct(frac)}) hold placeholders instead of empty cells; pandas does not see them as missing",
                         count=strong_total, fraction=frac, penalty=sat(frac, 0.25), details={"kind": "dataset"}))
    return out


@check("duplicates", dimension="uniqueness",
       description="Exact duplicate rows, and (with a target) identical features with different labels.")
def duplicates(ctx: Context):
    df = ctx.df
    n = len(df)
    if n < 2:
        return []
    try:
        dup = df.duplicated(keep="first").to_numpy()
    except TypeError:  # unhashable cells (lists / dicts)
        dup = df.astype(str).duplicated(keep="first").to_numpy()
    out: list[Issue] = []
    if dup.any():
        frac = float(dup.mean())
        out.append(Issue("duplicates", "uniqueness", "error" if frac >= 0.05 else "warning",
                         f"{int(dup.sum())} rows ({_pct(frac)}) repeat an earlier row exactly",
                         count=int(dup.sum()), fraction=frac, penalty=sat(frac, 0.2), rows=rows_of(dup)))
    if ctx.target:
        feats = df.drop(columns=[ctx.target])
        if feats.shape[1]:
            try:
                key = pd.util.hash_pandas_object(feats, index=False)
            except TypeError:
                key = pd.util.hash_pandas_object(feats.astype(str), index=False)
            grp = pd.DataFrame({"k": key.to_numpy(), "y": df[ctx.target].astype(str).to_numpy()})
            nun = grp.groupby("k")["y"].transform("nunique").to_numpy()
            size = grp.groupby("k")["y"].transform("size").to_numpy()
            conflict = (nun > 1) & (size > 1)
            if conflict.any():
                frac = float(conflict.mean())
                out.append(Issue("duplicates", "uniqueness", "error" if frac >= 0.01 else "warning",
                                 f"{int(conflict.sum())} rows ({_pct(frac)}) have identical features but different target values",
                                 count=int(conflict.sum()), fraction=frac, penalty=sat(frac, 0.1) ,
                                 rows=rows_of(conflict), details={"kind": "conflicting_labels"}))
    return out


@check("constant_columns", dimension="validity",
       description="Constant and near-constant columns, identifier-like columns, very high-cardinality text.")
def constant_columns(ctx: Context):
    df = ctx.df
    n = len(df)
    feats = ctx.features
    pen = col_penalty(len(feats))
    out: list[Issue] = []
    if n < 2:
        return out
    near = ctx.param("constant_columns", "near_constant_at", 0.995)
    for c in feats:
        s = df[c]
        nn = s.dropna()
        if nn.empty:
            continue
        try:
            vc = nn.value_counts()
        except TypeError:
            vc = nn.astype(str).value_counts()
        top = float(vc.iloc[0]) / len(nn)
        if len(vc) == 1:
            out.append(Issue("constant_columns", "validity", "warning", "column has a single value and carries no information",
                             column=str(c), count=n, fraction=1.0, penalty=pen, details={"value": str(vc.index[0])}))
            continue
        if top >= near:
            out.append(Issue("constant_columns", "validity", "info",
                             f"{_pct(top)} of values are '{vc.index[0]}'; almost no information",
                             column=str(c), fraction=top, penalty=pen * 0.5))
            continue
        uniq_ratio = len(vc) / len(nn)
        if not pd.api.types.is_float_dtype(s) and uniq_ratio >= 0.98 and n >= 20:
            kind = "numeric id/counter" if is_numeric_series(s) else "text identifier"
            name_hint = bool(re.search(r"(^|[^a-z])(id|uuid|guid|key|index|idx)([^a-z]|$)", str(c).lower()))
            if (not is_numeric_series(s)) or name_hint or (s.is_monotonic_increasing and pd.api.types.is_integer_dtype(s)):
                out.append(Issue("constant_columns", "validity", "info",
                                 f"every value is unique ({kind}); it should not be used as a feature",
                                 column=str(c), fraction=uniq_ratio, penalty=0.0, details={"kind": "identifier"}))
        elif not is_numeric_series(s) and len(vc) > 50 and uniq_ratio >= 0.5:
            out.append(Issue("constant_columns", "validity", "info",
                             f"{len(vc)} distinct values over {len(nn)} rows (high cardinality); encoding it will overfit",
                             column=str(c), count=len(vc), fraction=uniq_ratio, penalty=pen * 0.5,
                             details={"kind": "high_cardinality"}))
    return out


@check("mixed_types", dimension="validity",
       description="Text columns that mix numbers and words, or numbers stored as text.")
def mixed_types(ctx: Context):
    df = ctx.df
    feats = [c for c in df.columns if not is_numeric_series(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    pen = col_penalty(df.shape[1])
    out: list[Issue] = []
    for c in feats:
        s = df[c].dropna()
        if len(s) < 10:
            continue
        txt = s.astype(str).str.strip().str.replace(",", "", regex=False)
        num = pd.to_numeric(txt, errors="coerce")
        parse = float(num.notna().mean())
        if parse >= 0.98:
            note = "" if parse == 1.0 else f" ({int((num.isna()).sum())} entries do not parse)"
            out.append(Issue("mixed_types", "validity", "warning",
                             f"column looks numeric but is stored as text{note}; convert it before modelling",
                             column=str(c), fraction=parse, penalty=pen * 0.5, details={"kind": "numbers_as_text"}))
        elif 0.02 <= parse < 0.98:
            full = pd.to_numeric(df[c].astype(str).str.strip().str.replace(",", "", regex=False), errors="coerce").to_numpy()
            notna = df[c].notna().to_numpy()
            is_num = notna & ~np.isnan(full)
            is_word = notna & np.isnan(full)
            minority = is_word if parse >= 0.5 else is_num
            k = int(minority.sum())
            examples = df[c].astype(str)[minority].head(5).tolist()
            out.append(Issue("mixed_types", "validity", "warning",
                             f"column mixes numbers ({_pct(parse)}) and words; {k} entries break the pattern, e.g. {examples}",
                             column=str(c), count=k, fraction=k / len(s), penalty=pen,
                             rows=rows_of(minority), details={"kind": "mixed", "numeric_share": parse}))
    return out


def _norm(v: str) -> str:
    return re.sub(r"[\s_\-\.]+", " ", v.strip().lower())


@check("inconsistent_categories", dimension="validity",
       description="Category labels that differ only by case, spacing or punctuation ('Male', 'male ', 'MALE').")
def inconsistent_categories(ctx: Context):
    df = ctx.df
    pen = col_penalty(df.shape[1])
    out: list[Issue] = []
    for c in df.columns:
        s = df[c]
        if is_numeric_series(s) or pd.api.types.is_bool_dtype(s):
            continue
        raw = s.dropna().astype(str)
        if raw.nunique() > 500 or raw.nunique() < 2:
            continue
        vals = raw.unique()
        groups: dict[str, list[str]] = {}
        for v in vals:
            groups.setdefault(_norm(v), []).append(v)
        bad = {k: g for k, g in groups.items() if len(g) > 1}
        if bad:
            vc = raw.value_counts()
            members = {m for g in bad.values() for m in g}
            affected = int(vc[list(members)].sum())
            examples = [g[:4] for g in list(bad.values())[:3]]
            mask = (s.notna() & s.astype(str).isin(members)).to_numpy()
            out.append(Issue("inconsistent_categories", "validity", "warning",
                             f"{len(bad)} labels are spelled in several ways, e.g. {examples}",
                             column=str(c), count=affected, fraction=affected / len(raw), penalty=pen,
                             rows=rows_of(mask), details={"groups": [g for g in bad.values()][:20]}))
    return out


def _fences(x: np.ndarray, k: float):
    """Tukey fences on a robustly scaled axis. Returns (lo, hi, how) in the data's own units.

    * ``scale`` is the IQR, widened to (P90-P10)/1.9 for sharply peaked columns (1.9 makes the
      two equal for a normal distribution) so a spike at the median does not make everything
      look extreme.
    * Strictly positive, right-skewed columns (money, counts, durations) are judged on a log
      axis, because on the raw axis their natural tail always crosses the fence.
    """
    pos = x.min() > 0
    skew = float(pd.Series(x).skew()) if len(x) > 2 else 0.0
    use_log = bool(pos and skew > 1.0)
    v = np.log(x) if use_log else x
    q1, q3, p10, p90 = np.percentile(v, [25, 75, 10, 90])
    scale = max(q3 - q1, (p90 - p10) / 1.9)
    if scale <= 0:
        return None
    lo, hi = q1 - k * scale, q3 + k * scale
    if use_log:
        return float(np.exp(lo)), float(np.exp(hi)), "log scale"
    return float(lo), float(hi), "raw scale"


@check("outliers", dimension="validity",
       description="Extreme values per numeric column: beyond 3 (robustly scaled) IQR from the quartiles, on a log axis for skewed positive columns.")
def outliers(ctx: Context):
    df = ctx.df
    n = len(df)
    k = float(ctx.param("outliers", "iqr_k", 3.0))
    out: list[Issue] = []
    any_row = np.zeros(n, dtype=bool)
    cells = 0
    for c in ctx.numeric_columns():
        x = df[c].to_numpy(dtype=float)
        ok = np.isfinite(x)
        if ok.sum() < 20 or len(np.unique(x[ok])) <= 10:
            continue
        base = x[ok]
        fen = _fences(base, k)
        if fen is None:
            # zero-inflated / spiked column: judge the values that differ from the mode
            vals, counts = np.unique(base, return_counts=True)
            mode = vals[counts.argmax()]
            rest = base[base != mode]
            fen = _fences(rest, k) if len(rest) >= 20 and len(np.unique(rest)) > 10 else None
            if fen is None:
                continue
            lo, hi, how = fen
            mask = ok & (x != mode) & ((x < lo) | (x > hi))
            how = how + ", mode excluded"
        else:
            lo, hi, how = fen
            mask = ok & ((x < lo) | (x > hi))
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        any_row |= mask
        cells += cnt
        frac = cnt / int(ok.sum())
        out.append(Issue("outliers", "validity", "warning" if frac >= 0.02 else "info",
                         f"{cnt} extreme values ({_pct(frac)}): outside [{lo:.4g}, {hi:.4g}] ({k:g} IQR fences, {how})",
                         column=str(c), count=cnt, fraction=frac, penalty=0.0, rows=rows_of(mask),
                         details={"lower_fence": lo, "upper_fence": hi, "scale": how, "min": float(np.nanmin(x)), "max": float(np.nanmax(x))}))
    if out:
        frac = float(any_row.mean())
        out.append(Issue("outliers", "validity", "warning" if frac >= 0.05 else "info",
                         f"{int(any_row.sum())} rows ({_pct(frac)}) contain at least one extreme value",
                         count=int(any_row.sum()), fraction=frac, penalty=sat(frac, 0.3) * 0.5,
                         rows=rows_of(any_row), details={"kind": "dataset", "extreme_cells": cells}))
    return out


@check("redundant_features", dimension="validity",
       description="Pairs of numeric columns with |Pearson r| >= 0.98, and identical columns.")
def redundant_features(ctx: Context):
    cols = ctx.numeric_columns()
    if len(cols) < 2 or len(ctx.df) < 10:
        return []
    cols = cols[:300]
    sub = ctx.df[cols].astype(float)
    sub = sub.loc[:, sub.nunique(dropna=True) > 1]
    if sub.shape[1] < 2:
        return []
    corr = sub.corr().to_numpy()
    names = list(sub.columns)
    out: list[Issue] = []
    thr = float(ctx.param("redundant_features", "threshold", 0.98))
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = corr[i, j]
            if np.isfinite(r) and abs(r) >= thr:
                pairs.append((names[i], names[j], float(r)))
    pairs.sort(key=lambda t: -abs(t[2]))
    for a, b, r in pairs[:20]:
        out.append(Issue("redundant_features", "validity", "info" if abs(r) < 0.9999 else "warning",
                         f"'{a}' and '{b}' are almost the same column (r = {r:.4f})", column=f"{a} | {b}", penalty=0.0,
                         details={"a": a, "b": b, "r": r}))
    if pairs:
        out.append(Issue("redundant_features", "validity", "info", f"{len(pairs)} highly correlated column pairs",
                         count=len(pairs), penalty=min(0.15, 0.03 * len(pairs)), details={"kind": "dataset"}))
    return out
