"""Checks that compare the data with a reference table (typically the training set)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

from ..core import Context, Issue, check, rows_of
from ..helpers import encode_features, is_numeric_series, sat


def psi(ref: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """Population stability index with reference-quantile bins (a common credit-risk
    convention: <0.1 stable, 0.1-0.25 moderate, >0.25 large shift)."""
    ref = ref[np.isfinite(ref)]
    new = new[np.isfinite(new)]
    if len(ref) < 20 or len(new) < 20:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(new, edges)[0] / len(new)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def cramers_v(ref: pd.Series, new: pd.Series):
    both = pd.concat([ref.astype(str).to_frame("v").assign(g=0), new.astype(str).to_frame("v").assign(g=1)])
    ct = pd.crosstab(both["v"], both["g"])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0, 1.0
    chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
    n = ct.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))), float(p)


@check("drift", dimension="drift", needs_reference=True,
       description="Distribution shift vs the reference table: per-column KS / chi-square, adversarial validation (unless fast), row overlap.")
def drift(ctx: Context):
    ref, new = ctx.reference, ctx.df
    cols = [c for c in new.columns if c in ref.columns and c != ctx.target]
    if not cols or len(ref) < 20 or len(new) < 20:
        return []
    ks_min = float(ctx.param("drift", "ks_min", 0.1))
    v_min = float(ctx.param("drift", "cramers_min", 0.1))
    out: list[Issue] = []
    shifted = []
    for c in cols:
        a, b = ref[c], new[c]
        if is_numeric_series(a) and is_numeric_series(b):
            x, y = a.dropna().to_numpy(dtype=float), b.dropna().to_numpy(dtype=float)
            if len(x) < 20 or len(y) < 20:
                continue
            res = stats.ks_2samp(x, y)
            d, p = float(res.statistic), float(res.pvalue)
            if p < 1e-3 and d >= ks_min:
                pi = psi(x, y)
                shifted.append(c)
                out.append(Issue("drift", "drift", "error" if d >= 0.3 else "warning",
                                 f"distribution shifted (KS D = {d:.2f}, p = {p:.1e}; PSI {pi:.2f}; mean {x.mean():.4g} -> {y.mean():.4g})",
                                 column=str(c), fraction=d, penalty=0.0,
                                 details={"ks": d, "p": p, "psi": pi, "ref_mean": float(x.mean()), "new_mean": float(y.mean())}))
        else:
            v, p = cramers_v(a.dropna(), b.dropna())
            unseen = set(b.dropna().astype(str)) - set(a.dropna().astype(str))
            unseen_share = float(b.astype(str).isin(unseen).mean()) if unseen else 0.0
            if (p < 1e-3 and v >= v_min) or unseen_share >= 0.01:
                shifted.append(c)
                msg = f"category mix shifted (Cramer's V = {v:.2f}, p = {p:.1e})"
                if unseen_share >= 0.01:
                    msg += f"; {100 * unseen_share:.1f}% of rows have categories never seen in the reference"
                out.append(Issue("drift", "drift", "error" if v >= 0.3 or unseen_share >= 0.05 else "warning", msg,
                                 column=str(c), fraction=v, penalty=0.0,
                                 details={"cramers_v": v, "p": p, "unseen_share": unseen_share, "unseen_examples": sorted(unseen)[:5]}))
    # adversarial validation: can a model tell the two tables apart?
    n = min(len(ref), len(new), 5000)
    rng = np.random.default_rng(ctx.seed)
    ia = rng.choice(len(ref), n, replace=False)
    ib = rng.choice(len(new), n, replace=False)
    both = pd.concat([ref.iloc[ia][cols], new.iloc[ib][cols]], ignore_index=True)
    X = encode_features(both).fillna(-1e9)
    lab = np.r_[np.zeros(n), np.ones(n)]
    if X.shape[1] and not ctx.fast:
        rf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5, n_jobs=1, random_state=ctx.seed)
        pr = cross_val_predict(rf, X, lab, cv=StratifiedKFold(5, shuffle=True, random_state=ctx.seed), method="predict_proba")[:, 1]
        auc = float(roc_auc_score(lab, pr))
        rf.fit(X, lab)
        imp = sorted(zip(X.columns, rf.feature_importances_), key=lambda t: -t[1])[:5]
        if auc >= 0.6:
            sev = "error" if auc >= 0.75 else "warning"
            out.append(Issue("drift", "drift", sev,
                             f"a classifier separates the new data from the reference with AUC {auc:.2f} (0.5 = indistinguishable); "
                             f"most telling columns: {', '.join(str(a) for a, _ in imp[:3])}",
                             fraction=auc, penalty=sat(auc - 0.5, 0.25),
                             details={"kind": "adversarial_validation", "auc": auc,
                                      "top_features": [{"column": str(a), "importance": round(float(b), 4)} for a, b in imp]}))
        else:
            out.append(Issue("drift", "drift", "info", f"new data is hard to tell from the reference (adversarial AUC {auc:.2f})",
                             fraction=auc, penalty=0.0, details={"kind": "adversarial_validation", "auc": auc}))
    # exact row overlap (train/test contamination)
    try:
        key_new = pd.util.hash_pandas_object(new[cols], index=False)
        key_ref = set(pd.util.hash_pandas_object(ref[cols], index=False).tolist())
        overlap = key_new.isin(key_ref).to_numpy()
        if overlap.any():
            frac = float(overlap.mean())
            out.append(Issue("drift", "leakage", "error" if frac >= 0.05 else "warning",
                             f"{int(overlap.sum())} rows ({100 * frac:.1f}%) also appear in the reference table; "
                             "evaluation on them is contaminated",
                             count=int(overlap.sum()), fraction=frac, penalty=sat(frac, 0.2), rows=rows_of(overlap),
                             details={"kind": "row_overlap"}))
    except TypeError:
        pass
    # target distribution shift
    t = ctx.target
    if t and t in ref.columns and t in new.columns and not is_numeric_series(new[t]):
        v, p = cramers_v(ref[t].dropna(), new[t].dropna())
        if p < 1e-3 and v >= v_min:
            out.append(Issue("drift", "drift", "warning", f"the target's class mix shifted (Cramer's V = {v:.2f}, p = {p:.1e})",
                             column=t, fraction=v, penalty=0.1, details={"kind": "target_shift"}))
    if shifted:
        out.append(Issue("drift", "drift", "info", f"{len(shifted)} of {len(cols)} shared columns shifted",
                         count=len(shifted), penalty=min(1.0, 0.9 * len(shifted) / len(cols) + (0.1 if any(i.severity == "error" for i in out) else 0.0)), details={"kind": "dataset", "columns": shifted[:30]}))
    return out
