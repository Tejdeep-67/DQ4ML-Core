"""Benchmark of dq4ml.quality on public datasets with KNOWN injected problems.

Every number in docs/BENCHMARK.md comes from this script's CSV output (docs/results/quality/).
Experiments (each writes one CSV):

  clean      what the checks say about the untouched datasets (false-alarm profile)
  labels     label-noise detection: precision / recall / F1 vs injected flips (+ a plain-disagreement baseline)
  dups       exact-duplicate detection vs injected copies
  placeholders  disguised-missing detection ('?', 'N/A', -999 ...) vs injected cells
  outliers   outlier detection vs injected extreme values (+ plain Tukey 1.5 IQR baseline)
  leakage    detection of a column derived from the target, at several noise levels; false alarms on original columns
  drift      detection of a mean shift in one column between two random halves; false alarms with no shift
  downstream does the quality score track the real loss of test accuracy after corrupting the training data?
  runtime    wall-clock time vs number of rows (synthetic data, timing only)

Usage:  python scripts/quality_benchmark.py --out docs/results/quality --workers 6 [--only labels,dups]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from dq4ml.quality import analyze
from dq4ml.quality.checks.target import confident_label_issues, cross_val_proba
from dq4ml.quality.io import load_table

SAMPLES = ROOT / "data" / "samples"
BENCH = ROOT / "data" / "benchmark"
CLASSIFICATION = {
    "adult_income": (SAMPLES / "adult_income_10k.csv", "income"),
    "breast_cancer": (SAMPLES / "breast_cancer_wisconsin.csv", "diagnosis"),
    "wine_quality_red": (SAMPLES / "wine_quality_red.csv", "quality"),
    "credit_g": (BENCH / "credit_g.csv", "class"),
    "pima_diabetes": (BENCH / "pima_diabetes.csv", "class"),
}
REGRESSION = {
    "california_housing": (SAMPLES / "california_housing_5k.csv", "MedHouseVal"),
    "diabetes_progression": (SAMPLES / "diabetes_progression.csv", "disease_progression"),
}
ALL = {**CLASSIFICATION, **REGRESSION}
SEEDS = [0, 1, 2, 3, 4]


def load(name: str) -> tuple[pd.DataFrame, str]:
    path, target = ALL[name]
    df = load_table(path)
    if name == "breast_cancer" and "id" in df.columns:
        df = df.drop(columns=["id"])
    return df, target


def numeric_features(df: pd.DataFrame, target: str, min_unique: int = 11) -> list[str]:
    return [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() >= min_unique]


# ----------------------------------------------------------------------------------------
def exp_clean(_a):
    rows = []
    for name in ALL:
        df, tgt = load(name)
        rep = analyze(df, tgt, name=name)
        for i in rep.issues:
            if i["severity"] != "info":
                rows.append({"dataset": name, "rows": len(df), "columns": df.shape[1], "score": rep.score, "check": i["check"],
                             "column": i["column"], "severity": i["severity"], "count": i["count"], "fraction": i["fraction"],
                             "message": i["message"]})
        rows.append({"dataset": name, "rows": len(df), "columns": df.shape[1], "score": rep.score, "check": "__summary__",
                     "column": None, "severity": rep.grade, "count": len(rep.issues), "fraction": None, "message": json.dumps(rep.dimensions)})
    return pd.DataFrame(rows)


def _labels_task(name, rate, seed):
    df, tgt = load(name)
    # drop natural duplicates and rows with missing labels so the only changes are the injected flips
    df = df.drop_duplicates().dropna(subset=[tgt]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    classes = np.array(sorted(df[tgt].astype(str).unique()))
    y = df[tgt].astype(str).to_numpy().copy()
    k = int(round(rate * len(df)))
    flip = rng.choice(len(df), size=k, replace=False) if k else np.array([], dtype=int)
    for i in flip:
        y[i] = rng.choice(classes[classes != y[i]])
    d2 = df.copy()
    d2[tgt] = y
    res = cross_val_proba(d2, tgt, seed=seed)
    pos, lab, cls, proba, _ = res
    mask, best, margin, _t = confident_label_issues(proba, lab, cls)
    truth = np.zeros(len(df), dtype=bool)
    truth[flip] = True
    out = []
    # baseline: plain disagreement between the out-of-fold argmax and the given label
    disagree = cls[proba.argmax(1)] != lab
    for method, m in (("confident_learning", mask), ("plain_disagreement", disagree)):
        flagged = np.zeros(len(df), dtype=bool)
        flagged[pos[m]] = True
        tp = int((flagged & truth).sum())
        prec = tp / flagged.sum() if flagged.sum() else float("nan")
        rec = tp / truth.sum() if truth.sum() else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec > 0) else float("nan")
        # precision at k = number of injected flips, ranking by margin (rank quality, independent of the threshold)
        out.append({"dataset": name, "rate": rate, "seed": seed, "method": method, "rows": len(df), "flagged": int(flagged.sum()),
                    "injected": int(truth.sum()), "precision": prec, "recall": rec, "f1": f1,
                    "est_noise_rate": flagged.mean()})
    return out


def exp_labels(a):
    names = [n for n in CLASSIFICATION if n != "wine_quality_red"] + ["wine_quality_red"]
    tasks = [(n, r, s) for n in names for r in (0.0, 0.02, 0.05, 0.10, 0.20) for s in SEEDS]
    res = Parallel(n_jobs=a.workers)(delayed(_labels_task)(*t) for t in tasks)
    return pd.DataFrame([r for rs in res for r in rs])


def _dups_task(name, rate, seed):
    df, tgt = load(name)
    df = df.drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    k = int(round(rate * len(df)))
    src = rng.choice(len(df), size=k, replace=False)
    d2 = pd.concat([df, df.iloc[src]], ignore_index=True)
    truth = np.zeros(len(d2), dtype=bool)
    truth[len(df):] = True
    rep = analyze(d2, tgt, checks=["duplicates"], name=name)
    # the issue lists at most 200 row indices, so compare the reported *count* (and spot-check the rows in the tests)
    cnt = 0
    for i in rep.issues:
        if i["check"] == "duplicates" and i["details"].get("kind") != "conflicting_labels":
            cnt = i["count"]
    return {"dataset": name, "rate": rate, "seed": seed, "injected": int(truth.sum()), "reported_count": int(cnt),
            "count_correct": bool(cnt == truth.sum()), "score_uniqueness": rep.dimensions["uniqueness"]}


def exp_dups(a):
    tasks = [(n, r, s) for n in ALL for r in (0.0, 0.01, 0.05, 0.10, 0.20) for s in SEEDS[:3]]
    return pd.DataFrame(Parallel(n_jobs=a.workers)(delayed(_dups_task)(*t) for t in tasks))


def _placeholders_task(name, rate, seed):
    df, tgt = load(name)
    rng = np.random.default_rng(seed)
    feats = [c for c in df.columns if c != tgt]
    cols = list(rng.choice(feats, size=min(3, len(feats)), replace=False))
    d2 = df.copy()
    truth = {}
    for c in cols:
        k = int(round(rate * len(d2)))
        idx = rng.choice(len(d2), size=k, replace=False)
        if pd.api.types.is_numeric_dtype(d2[c]):
            d2[c] = d2[c].astype(float)
            d2.loc[d2.index[idx], c] = -999.0
        else:
            tok = rng.choice(["?", "N/A", "unknown", "-", "null"], size=k)
            d2[c] = d2[c].astype(object)
            d2.loc[d2.index[idx], c] = tok
        truth[c] = k
    rep = analyze(d2, tgt, checks=["disguised_missing"], name=name)
    found = {i["column"]: i for i in rep.issues if i["check"] == "disguised_missing" and i["column"]}
    out = []
    pre = {i["column"]: i["count"] for i in analyze(df, tgt, checks=["disguised_missing"]).issues if i["column"]}
    for c in cols:
        got = found.get(c)
        out.append({"dataset": name, "rate": rate, "seed": seed, "column": c, "injected": truth[c], "pre_existing": pre.get(c, 0),
                    "reported": got["count"] if got else 0,
                    "detected": bool(got) and truth[c] > 0, "exact": (got["count"] if got else 0) - pre.get(c, 0) == truth[c]})
    return out


def exp_placeholders(a):
    tasks = [(n, r, s) for n in ALL for r in (0.01, 0.05, 0.10, 0.20) for s in SEEDS[:3]]
    res = Parallel(n_jobs=a.workers)(delayed(_placeholders_task)(*t) for t in tasks)
    return pd.DataFrame([r for rs in res for r in rs])


def _tukey15(x):
    q1, q3 = np.nanpercentile(x, [25, 75])
    iqr = q3 - q1
    return (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)


def _outliers_task(name, rate, mag, seed):
    df, tgt = load(name)
    rng = np.random.default_rng(seed)
    cand = numeric_features(df, tgt)
    if not cand:
        return []
    col = str(rng.choice(cand))
    x = df[col].to_numpy(dtype=float).copy()
    ok = np.isfinite(x)
    sd = np.nanstd(x)
    k = int(round(rate * ok.sum()))
    idx = rng.choice(np.flatnonzero(ok), size=k, replace=False)
    sign = rng.choice([-1, 1], size=k)
    x2 = x.copy()
    x2[idx] = np.nanmean(x) + sign * mag * sd
    d2 = df.copy()
    d2[col] = x2
    truth = np.zeros(len(df), dtype=bool)
    truth[idx] = True
    rep = analyze(d2, tgt, checks=["outliers"], name=name)
    iss = [i for i in rep.issues if i["check"] == "outliers" and i["column"] == col]
    flagged_dq = np.zeros(len(df), dtype=bool)
    if iss:
        flagged_dq[iss[0]["rows"]] = True
        if iss[0]["count"] > len(iss[0]["rows"]):  # row list is capped at 200 -> recompute from the fences
            lo, hi = iss[0]["details"]["lower_fence"], iss[0]["details"]["upper_fence"]
            flagged_dq = np.isfinite(x2) & ((x2 < lo) | (x2 > hi))
    flagged_t = np.isfinite(x2) & _tukey15(x2)
    out = []
    for method, f in (("dq4ml", flagged_dq), ("tukey_1.5_iqr", flagged_t)):
        tp = int((f & truth).sum())
        out.append({"dataset": name, "column": col, "rate": rate, "magnitude_sd": mag, "seed": seed, "method": method,
                    "injected": int(truth.sum()), "flagged": int(f.sum()), "precision": tp / f.sum() if f.sum() else float("nan"),
                    "recall": tp / truth.sum() if truth.sum() else float("nan"),
                    "natural_flag_rate": float((f & ~truth).sum() / max(1, (~truth & np.isfinite(x2)).sum()))})
    return out


def exp_outliers(a):
    tasks = [(n, r, m, s) for n in ALL for r in (0.01, 0.05) for m in (4, 6, 10) for s in SEEDS[:3]]
    res = Parallel(n_jobs=a.workers)(delayed(_outliers_task)(*t) for t in tasks)
    return pd.DataFrame([r for rs in res for r in rs])


def _leak_task(name, variant, level, seed):
    df, tgt = load(name)
    rng = np.random.default_rng(seed)
    y = df[tgt].astype(str)
    classes = sorted(y.unique())
    code = y.map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=float)
    d2 = df.copy()
    if variant == "noisy_numeric_copy":
        d2["leak"] = code + rng.normal(0, level, len(df)) * max(1.0, code.std())
    elif variant == "flipped_text_copy":
        txt = y.to_numpy().astype(object).copy()
        flip = rng.random(len(df)) < level
        txt[flip] = rng.choice(classes, size=int(flip.sum()))
        d2["leak"] = txt
    rep = analyze(d2, tgt, checks=["target_leakage"], name=name)
    on_leak = [i for i in rep.issues if i["check"] == "target_leakage" and i["column"] == "leak"]
    others = [i for i in rep.issues if i["check"] == "target_leakage" and i["column"] != "leak"]
    return {"dataset": name, "variant": variant, "level": level, "seed": seed, "detected": bool(on_leak),
            "severity": on_leak[0]["severity"] if on_leak else None, "skill": on_leak[0]["details"]["skill"] if on_leak else None,
            "false_alarms_on_original_columns": len(others), "original_columns": df.shape[1] - 1}


def exp_leakage(a):
    cls = [n for n in CLASSIFICATION if n != "wine_quality_red"] + ["wine_quality_red"]
    tasks = [(n, "noisy_numeric_copy", lv, s) for n in cls for lv in (0.0, 0.05, 0.2, 0.5, 1.0) for s in SEEDS[:3]]
    tasks += [(n, "flipped_text_copy", lv, s) for n in cls for lv in (0.0, 0.02, 0.1, 0.3, 0.5) for s in SEEDS[:3]]
    return pd.DataFrame(Parallel(n_jobs=a.workers)(delayed(_leak_task)(*t) for t in tasks))


def _drift_task(name, delta, seed):
    df, tgt = load(name)
    df = df.drop_duplicates().reset_index(drop=True)  # copies on both sides of a split would be (correctly) reported as contamination
    rng = np.random.default_rng(seed)
    cand = numeric_features(df, tgt)
    col = str(rng.choice(cand)) if cand else None
    ref, new = train_test_split(df, test_size=0.4, random_state=seed)
    new = new.copy()
    if delta > 0 and col:
        new[col] = new[col].astype(float) + delta * df[col].astype(float).std()
    rep = analyze(new, tgt, reference=ref, checks=["drift"], name=name, seed=seed)
    dr = [i for i in rep.issues if i["check"] == "drift"]
    adv = [i for i in dr if i["details"].get("kind") == "adversarial_validation"]
    col_flag = [i for i in dr if i["column"] == col and i["severity"] != "info"]
    other_flag = [i for i in dr if i["column"] and i["column"] != col and i["severity"] != "info" and i["details"].get("kind") is None]
    return {"dataset": name, "delta_sd": delta, "seed": seed, "column": col, "column_flagged": bool(col_flag),
            "other_columns_flagged": len(other_flag), "adversarial_auc": adv[0]["details"]["auc"] if adv else None,
            "drift_score": rep.dimensions["drift"], "any_warning": any(i["severity"] in ("warning", "error") for i in dr)}


def exp_drift(a):
    cls = [n for n in ALL]
    tasks = [(n, d, s) for n in cls for d in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0) for s in (SEEDS * 3)]
    return pd.DataFrame(Parallel(n_jobs=a.workers)(delayed(_drift_task)(*t) for t in tasks))


# ---------------------------------------------------------------------------------------
def _model(Xtr, kind):
    num = [c for c in Xtr.columns if pd.api.types.is_numeric_dtype(Xtr[c])]
    cat = [c for c in Xtr.columns if c not in num]
    if kind == "logreg":
        pre = ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                                 ("c", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat)])
        return make_pipeline(pre, LogisticRegression(max_iter=500))
    pre = ColumnTransformer([("n", "passthrough", num), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    return make_pipeline(pre, HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=0))


def _downstream_task(name, kind, level, seed):
    df, tgt = load(name)
    df = df.dropna(subset=[tgt]).reset_index(drop=True)
    y = df[tgt].astype(str)
    X = df.drop(columns=[tgt])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y if y.value_counts().min() >= 2 else None, random_state=seed)
    Xtr, ytr = Xtr.reset_index(drop=True), ytr.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    classes = sorted(y.unique())
    Xc, yc = Xtr.copy(), ytr.copy()
    if kind == "label_noise":
        k = int(level * len(yc))
        for i in rng.choice(len(yc), size=k, replace=False):
            yc[i] = rng.choice([c for c in classes if c != yc[i]])
    elif kind == "imbalance":      # undersample the smallest class to `level` x the largest class
        vc = yc.value_counts()
        minority, maj_n = vc.index[-1], vc.iloc[0]
        keep_n = max(5, int(level * maj_n))
        idx_m = np.flatnonzero(yc == minority)
        drop = set(rng.choice(idx_m, size=max(0, len(idx_m) - keep_n), replace=False)) if len(idx_m) > keep_n else set()
        keep = [i for i in range(len(yc)) if i not in drop]
        Xc, yc = Xc.iloc[keep].reset_index(drop=True), yc.iloc[keep].reset_index(drop=True)
    elif kind == "missing":
        for c in Xc.columns:
            m = rng.random(len(Xc)) < level
            Xc[c] = Xc[c].astype(object).where(~m, np.nan) if not pd.api.types.is_numeric_dtype(Xc[c]) else Xc[c].astype(float).where(~m, np.nan)
    elif kind == "outliers":
        for c in numeric_features(df, tgt)[:5]:
            m = rng.random(len(Xc)) < level
            sd = Xc[c].astype(float).std()
            Xc[c] = Xc[c].astype(float)
            Xc.loc[m, c] = Xc[c].mean() + rng.choice([-1, 1], size=int(m.sum())) * 10 * sd
    elif kind == "duplicates":
        k = int(level * len(Xc))
        src = rng.choice(len(Xc), size=k, replace=False)
        Xc = pd.concat([Xc, Xc.iloc[src]], ignore_index=True)
        yc = pd.concat([yc, yc.iloc[src]], ignore_index=True)
    elif kind == "none":
        pass
    out = []
    accs = {}
    for variant, (a_, b_) in (("clean", (Xtr, ytr)), ("corrupted", (Xc, yc))):
        m = _model(a_, "hgb")
        m2 = _model(a_, "logreg")
        for mk, mm in (("hgb", m), ("logreg", m2)):
            try:
                mm.fit(a_, b_)
                accs[(variant, mk)] = balanced_accuracy_score(yte, mm.predict(Xte))
            except Exception:
                accs[(variant, mk)] = float("nan")
    d = Xc.copy()
    d[tgt] = yc.to_numpy()
    rep = analyze(d, tgt, name=name, seed=seed)
    for mk in ("hgb", "logreg"):
        out.append({"dataset": name, "model": mk, "corruption": kind, "level": level, "seed": seed, "score": rep.score,
                    "label_quality": rep.dimensions["label_quality"], "balance": rep.dimensions["balance"],
                    "validity": rep.dimensions["validity"], "completeness": rep.dimensions["completeness"],
                    "uniqueness": rep.dimensions["uniqueness"],
                    "bacc_clean": accs[("clean", mk)], "bacc_corrupted": accs[("corrupted", mk)],
                    "bacc_drop": accs[("clean", mk)] - accs[("corrupted", mk)]})
    return out


def exp_downstream(a):
    names = ["adult_income", "breast_cancer", "credit_g", "pima_diabetes"]
    grid = [("none", 0.0)] + [("label_noise", v) for v in (0.05, 0.10, 0.20, 0.30, 0.40)] + [("imbalance", v) for v in (0.5, 0.2, 0.1, 0.05)] \
        + [("missing", 0.2), ("outliers", 0.05), ("duplicates", 0.2)]
    tasks = [(n, k, v, s) for n in names for (k, v) in grid for s in SEEDS[:3]]
    res = Parallel(n_jobs=a.workers)(delayed(_downstream_task)(*t) for t in tasks)
    return pd.DataFrame([r for rs in res for r in rs])


def exp_runtime(_a):
    from sklearn.datasets import make_classification
    rows = []
    for n in (1_000, 10_000, 50_000, 100_000, 200_000):
        X, y = make_classification(n_samples=n, n_features=20, n_informative=8, n_redundant=2, flip_y=0.01, random_state=0)
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(20)])
        df["y"] = y
        for fast in (True, False):
            t = time.perf_counter()
            analyze(df, "y", fast=fast)
            rows.append({"rows": n, "columns": 21, "mode": "fast (no model-based checks)" if fast else "full", "seconds": round(time.perf_counter() - t, 2)})
    return pd.DataFrame(rows)


EXPERIMENTS = {"clean": exp_clean, "labels": exp_labels, "dups": exp_dups, "placeholders": exp_placeholders, "outliers": exp_outliers,
               "leakage": exp_leakage, "drift": exp_drift, "downstream": exp_downstream, "runtime": exp_runtime}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "quality"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", help="comma list of experiments")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.only.split(",") if a.only else list(EXPERIMENTS)
    import sklearn, scipy
    from dq4ml import __version__
    meta = {"dq4ml": __version__, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "scipy": scipy.__version__, "cpu_count": os.cpu_count(), "seeds": SEEDS,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "experiments": {}}
    mp = out / "meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        meta["experiments"] = old.get("experiments", {})
    for n in names:
        t = time.perf_counter()
        df = EXPERIMENTS[n](a)
        df.to_csv(out / f"{n}.csv", index=False)
        meta["experiments"][n] = {"rows": len(df), "seconds": round(time.perf_counter() - t, 1)}
        print(f"{n}: {len(df)} rows in {time.perf_counter() - t:.0f}s", flush=True)
        mp.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
