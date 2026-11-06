"""Checks that use the target column: balance, sample size, label errors, leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..core import Context, Issue, check, rows_of
from ..helpers import encode_features, infer_task, is_numeric_series, sat

MAX_ROWS_MODEL = 20000  # model-based checks subsample above this many rows (seeded)


def task_of(ctx: Context) -> str:
    return ctx.task or infer_task(ctx.y)


def _sample_positions(n: int, seed: int, cap: int = MAX_ROWS_MODEL) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=cap, replace=False))


@check("class_balance", dimension="balance", needs_target=True,
       description="Majority/minority ratio of the classes, tiny classes; skewness for a numeric target.")
def class_balance(ctx: Context):
    y = ctx.y
    yy = y.dropna()
    out: list[Issue] = []
    if yy.empty:
        return out
    if task_of(ctx) == "classification":
        vc = yy.astype(str).value_counts()
        k = len(vc)
        if k < 2:
            return [Issue("class_balance", "balance", "error", "the target has a single class; nothing can be learned",
                          column=ctx.target, penalty=1.0, details={"classes": vc.to_dict()})]
        if k > 100:
            return [Issue("class_balance", "balance", "warning",
                          f"the target has {k} distinct values; is this a regression target?", column=ctx.target, penalty=0.1)]
        ratio = float(vc.iloc[0] / vc.iloc[-1])
        minority_share = float(vc.iloc[-1] / vc.sum())
        details = {"classes": {str(a): int(b) for a, b in vc.items()}, "imbalance_ratio": ratio, "minority_share": minority_share}
        if ratio >= 3:
            sev = "error" if ratio >= 10 else "warning"
            out.append(Issue("class_balance", "balance", sev,
                             f"imbalanced classes: '{vc.index[0]}' is {ratio:.1f}x more frequent than '{vc.index[-1]}' (minority {100 * minority_share:.1f}%)",
                             column=ctx.target, count=int(vc.iloc[-1]), fraction=minority_share,
                             penalty=sat(np.log10(ratio), 2.0), details=details))
        tiny = [str(a) for a, b in vc.items() if b < 10]
        if tiny:
            out.append(Issue("class_balance", "balance", "error",
                             f"{len(tiny)} class(es) have fewer than 10 examples: {tiny[:5]}", column=ctx.target,
                             penalty=min(0.5, 0.15 * len(tiny)), details={"tiny_classes": tiny}))
    else:
        x = pd.to_numeric(yy, errors="coerce").dropna()
        if x.nunique() <= 1:
            return [Issue("class_balance", "balance", "error", "the target is constant", column=ctx.target, penalty=1.0)]
        sk = float(x.skew())
        if abs(sk) >= 2:
            out.append(Issue("class_balance", "balance", "warning",
                             f"the target is strongly skewed (skewness {sk:.2f}); consider a log transform or a robust loss",
                             column=ctx.target, penalty=sat(abs(sk) - 2, 6) * 0.3, details={"skew": sk}))
    return out


@check("sample_size", dimension="balance",
       description="Too few rows for the number of columns (or per class).")
def sample_size(ctx: Context):
    n = len(ctx.df)
    p = max(1, len(ctx.features))
    out: list[Issue] = []
    if n < 100:
        out.append(Issue("sample_size", "balance", "error", f"only {n} rows; estimates will be unstable",
                         count=n, penalty=0.5))
    ratio = n / p
    if n >= 100 and ratio < 10:
        out.append(Issue("sample_size", "balance", "warning",
                         f"{n} rows for {p} feature columns ({ratio:.1f} rows per column); expect overfitting",
                         count=n, penalty=0.3 * (1 - ratio / 10)))
    return out


# ---------------------------------------------------------------------------------------
# Label errors - "confident learning" (Northcutt, Jiang & Chuang, 2021, JAIR 70)
# ---------------------------------------------------------------------------------------

def confident_label_issues(proba: np.ndarray, labels: np.ndarray, classes: np.ndarray):
    """Rows whose given label disagrees with a *confident* prediction.

    ``proba`` are out-of-sample predicted probabilities. Per class j the threshold t_j is the
    mean predicted probability of class j over the rows labelled j (the model's typical
    self-confidence). A row is a suspected label error when some other class k has
    p[k] >= t_k and k is the most probable among the classes that clear their threshold.
    Returns (mask, suggested_class_index, margin) where margin = p[suggested] - p[given].
    """
    n, k = proba.shape
    idx = np.searchsorted(classes, labels)
    t = np.array([proba[idx == j, j].mean() if (idx == j).any() else 1.0 for j in range(k)])
    above = proba >= t[None, :]
    masked = np.where(above, proba, -1.0)
    best = masked.argmax(axis=1)
    has = above.any(axis=1)
    mask = has & (best != idx)
    margin = proba[np.arange(n), best] - proba[np.arange(n), idx]
    return mask, best, margin, t


def cross_val_proba(df: pd.DataFrame, target: str, seed: int = 0, max_iter: int = 100, cap: int = MAX_ROWS_MODEL):
    """Out-of-fold class probabilities for the labelled rows (subsampled to ``cap`` rows).

    Returns ``(positions, labels, classes, proba, folds)`` or ``None`` when there are too few
    rows per class; ``positions`` are row positions in ``df``.
    """
    y_all = df[target]
    have = y_all.notna().to_numpy()
    pos = np.flatnonzero(have)[_sample_positions(int(have.sum()), seed, cap)]
    y = y_all.iloc[pos].astype(str)
    vc = y.value_counts()
    if len(vc) < 2 or len(vc) > 50:
        return None
    cv = int(min(5, vc.min()))
    if cv < 2 or len(y) < 40:
        return "too_small"
    X = encode_features(df.drop(columns=[target]).iloc[pos])
    if X.shape[1] == 0:
        return None
    model = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, early_stopping=False, random_state=seed)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    classes = np.array(sorted(vc.index))
    proba = cross_val_predict(model, X, y.to_numpy(), cv=skf, method="predict_proba")
    return pos, y.to_numpy(), classes, proba, cv


@check("label_errors", dimension="label_quality", needs_target=True, expensive=True,
       description="Rows whose label a cross-validated model confidently disagrees with (confident learning).")
def label_errors(ctx: Context):
    if task_of(ctx) != "classification":
        return []
    res = cross_val_proba(ctx.df, ctx.target, ctx.seed, int(ctx.param("label_errors", "max_iter", 100)))
    if res is None:
        return []
    if isinstance(res, str):
        return [Issue("label_errors", "label_quality", "info",
                      "skipped: too few rows in the smallest class for cross-validation", penalty=0.0)]
    base_idx, y_arr, classes, proba, cv = res
    y = pd.Series(y_arr)
    mask, best, margin, _ = confident_label_issues(proba, y_arr, classes)
    cnt = int(mask.sum())
    frac = cnt / len(y)
    if cnt == 0:
        return [Issue("label_errors", "label_quality", "info", "no confident label disagreements found",
                      fraction=0.0, penalty=0.0, details={"rows_checked": int(len(y)), "folds": cv})]
    order = np.argsort(-margin[mask])
    flagged = np.flatnonzero(mask)[order]
    rows = [int(base_idx[i]) for i in flagged]
    top = [{"row": int(base_idx[i]), "given": str(y.iloc[i]), "suggested": str(classes[best[i]]),
            "confidence": round(float(proba[i, best[i]]), 4), "margin": round(float(margin[i]), 4)} for i in flagged[:50]]
    sev = "error" if frac >= 0.10 else "warning" if frac >= 0.03 else "info"
    return [Issue("label_errors", "label_quality", sev,
                  f"{cnt} rows ({100 * frac:.1f}%) have a label that a cross-validated model confidently disagrees with; "
                  "review the top-ranked ones, an upper-bound estimate of label noise",
                  column=ctx.target, count=cnt, fraction=frac, penalty=sat(frac, 0.5), rows=rows,
                  details={"method": "confident learning (per-class mean-confidence thresholds, 5-fold HistGradientBoosting)",
                           "rows_checked": int(len(y)), "folds": cv, "top": top})]


# ---------------------------------------------------------------------------------------
# Target leakage - single-feature predictive power
# ---------------------------------------------------------------------------------------

def _balanced_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cls = np.unique(y_true)
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in cls]))


def single_feature_skill(x: pd.Series, y: np.ndarray, task: str, seed: int, folds: int = 3) -> float:
    """Cross-validated skill of ONE column predicting the target, scaled so 0 = no better than
    chance/mean and 1 = perfect: balanced-accuracy skill for classes, R^2 for numbers.
    Numeric columns use a small decision tree; text columns use per-category majority/mean."""
    n = len(y)
    if n < 30:
        return 0.0
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fold = np.empty(n, dtype=int)
    fold[perm] = np.arange(n) % folds
    clf = task == "classification"
    pred = np.empty(n, dtype=object if clf else float)
    numeric = is_numeric_series(x)
    xv = x.to_numpy(dtype=float) if numeric else x.astype("object").where(x.notna(), "__nan__").astype(str).to_numpy()
    for f in range(folds):
        tr, te = fold != f, fold == f
        if numeric:
            leaf = max(3, int(0.002 * n))
            m = (DecisionTreeClassifier if clf else DecisionTreeRegressor)(max_leaf_nodes=64, min_samples_leaf=leaf, random_state=seed)
            m.fit(xv[tr].reshape(-1, 1), y[tr])
            pred[te] = m.predict(xv[te].reshape(-1, 1))
        else:
            d = pd.DataFrame({"x": xv[tr], "y": y[tr]})
            if clf:
                table = d.groupby("x")["y"].agg(lambda s: s.value_counts().index[0])
                default = d["y"].value_counts().index[0]
            else:
                table = d.groupby("x")["y"].mean()
                default = d["y"].mean()
            pred[te] = pd.Series(xv[te]).map(table).fillna(default).to_numpy()
    if clf:
        k = len(np.unique(y))
        return float(max(0.0, (_balanced_acc(y, pred.astype(str)) - 1 / k) / (1 - 1 / k)))
    yy = y.astype(float)
    ss_res = float(((yy - pred.astype(float)) ** 2).sum())
    ss_tot = float(((yy - yy.mean()) ** 2).sum())
    return float(max(0.0, 1 - ss_res / ss_tot)) if ss_tot > 0 else 0.0


@check("target_leakage", dimension="leakage", needs_target=True, expensive=True,
       description="Single columns that (almost) determine the target on their own - usually a leak, not a feature.")
def target_leakage(ctx: Context):
    task = task_of(ctx)
    df = ctx.df
    have = df[ctx.target].notna().to_numpy()
    pos = np.flatnonzero(have)[_sample_positions(int(have.sum()), ctx.seed, 10000)]
    sub = df.iloc[pos]
    y = sub[ctx.target].to_numpy()
    if task == "classification":
        y = y.astype(str)
        if len(np.unique(y)) < 2:
            return []
    else:
        y = pd.to_numeric(sub[ctx.target], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(y).all():
            keep = np.isfinite(y)
            sub, y = sub[keep], y[keep]
    err_at = float(ctx.param("target_leakage", "error_at", 0.99))
    warn_at = float(ctx.param("target_leakage", "warn_at", 0.95))
    out: list[Issue] = []
    scored = []
    for c in ctx.features[:200]:
        s = sub[c]
        if s.notna().sum() < 30 or s.nunique(dropna=True) < 2:
            continue
        if not is_numeric_series(s) and s.nunique() > 0.5 * len(s):
            continue  # identifier-like text: per-category lookup would memorise
        skill = single_feature_skill(s, y, task, ctx.seed)
        scored.append((str(c), skill))
        if skill >= warn_at:
            sev = "error" if skill >= err_at else "warning"
            out.append(Issue("target_leakage", "leakage", sev,
                             f"'{c}' alone predicts the target almost perfectly (cross-validated skill {skill:.3f}); "
                             "it is probably derived from the target or only known after the outcome",
                             column=str(c), fraction=skill, penalty=0.5 if sev == "error" else 0.2,
                             details={"skill": skill, "metric": "balanced-accuracy skill" if task == "classification" else "R2"}))
    if scored:
        scored.sort(key=lambda t: -t[1])
        for issue in out:
            issue.details["rank_of_top_skills"] = [{"column": a, "skill": round(b, 4)} for a, b in scored[:5]]
    return out
