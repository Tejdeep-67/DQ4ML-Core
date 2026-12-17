"""Controlled experiment runner: baseline vs corrupted vs remediated.

For every run (one random seed):
  1. split the prepared data once into train / test (stratified for classification)
  2. natural missing values: impute with median / mode fitted on the training part
     (the profile reports them separately; they are not called "clean")
  3. BASELINE   - train on the training part as it is
  4. CORRUPTED  - inject the chosen data quality problem into a copy of the
                  training part only, train without remediation
  5. REMEDIATED - apply the remediation to the corrupted training data, train
  6. evaluate all three models on the SAME untouched test partition

The same model class, hyperparameters and random seed are used in all three
conditions. Preprocessing (scaling / one-hot encoding) is fitted inside each
condition's pipeline on its own training data only.
"""
import platform
import sys
import time
import uuid

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from . import __version__
from .corruption import DUPLICATE_MODES, PAPER_ISSUES, SEVERITY_PRESETS, inject_duplicates, inject_imbalance, inject_mislabeled, inject_missing, inject_outliers, resolve_severity
from .errors import DQError
from .explain import explain_condition, tree_rows_allowed
from .limits import SERVER_LIMITS
from .metrics import classification_metrics, default_primary, metric_info, regression_metrics, score_outputs
from .models import MODELS, build_pipeline, validate_params
from .recovery import compare_conditions
from .remediation import CATALOG, PAPER_STRATEGIES, method_params, remediate_duplicates, remediate_imbalance, remediate_mislabeled, remediate_missing, remediate_outliers
from .schema import analyze_target, prepare_xy
from .stats import adjust_family, mcnemar, paired_t, wilcoxon_paired
from .utils import fingerprint, jsonsafe, utcnow_iso

ISSUES = ("missing", "outliers", "duplicates", "mislabeled", "imbalance")
CONDITIONS = ("baseline", "corrupted", "remediated")
MISSING_PLACEHOLDER_NUM = 0.0
MISSING_PLACEHOLDER_CAT = "__missing__"


def library_versions():
    import scipy
    import sklearn
    try:
        import imblearn
        imb = imblearn.__version__
    except Exception:
        imb = None
    try:
        import xgboost
        xgb_v = xgboost.__version__
    except Exception:
        xgb_v = None
    return {
        "dq4ml": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "xgboost": xgb_v,
        "imbalanced-learn": imb,
        "runtime": "pyodide (browser)" if sys.platform == "emscripten" else f"cpython ({platform.system()})",
    }


# ------------------------------------------------------------------ config

def normalize_config(cfg: dict, df: pd.DataFrame, schema: list, limits=SERVER_LIMITS) -> dict:
    """Validate an experiment configuration and fill in defaults. Raises DQError."""
    if not isinstance(cfg, dict):
        raise DQError("Experiment configuration must be an object.")
    target = cfg.get("target")
    if not target:
        raise DQError("Select a target column.", code="no_target")
    tinfo = analyze_target(df, schema, target, cfg.get("task_type"), limits)
    if not tinfo["valid"]:
        raise DQError(" ".join(tinfo["messages"]), code="invalid_target")
    task = tinfo["task_type"]

    issue = cfg.get("issue")
    if issue not in ISSUES:
        raise DQError("Choose a data quality issue: missing, outliers, duplicates, mislabeled or imbalance.", code="bad_issue")
    if issue in ("imbalance", "mislabeled") and task != "classification":
        raise DQError(f"{issue.capitalize()} only applies to classification targets.", code="bad_issue")

    model = (cfg.get("model") or {}).get("name")
    if model not in MODELS:
        raise DQError("Choose a model.", code="bad_model")
    if MODELS[model]["task"] != task:
        raise DQError(f"{MODELS[model]['label']} is a {MODELS[model]['task']} model but the task is {task}.", code="bad_model")
    model_params = validate_params(model, (cfg.get("model") or {}).get("params"))

    features_num = [c["name"] for c in schema if c["role"] == "feature" and c["type"] == "numeric" and c["name"] != target]
    features_cat = [c["name"] for c in schema if c["role"] == "feature" and c["type"] == "categorical" and c["name"] != target]

    corr = dict(cfg.get("corruption") or {})
    mode = corr.get("mode", "inject")
    if mode not in ("inject", "none"):
        raise DQError("Corruption mode must be 'inject' or 'none'.")
    if mode == "none" and issue == "missing":
        raise DQError("'No injected corruption' is only available for imbalance and outliers; natural missing values are "
                      "already imputed as part of baseline preparation.", code="bad_mode")
    severity = corr.get("severity", "medium")
    if mode == "inject":
        value = resolve_severity(issue, severity, corr.get("value"))
    else:
        severity, value = "none", None
    c_out = {"mode": mode, "severity": severity, "value": value}
    if issue == "missing":
        cols = corr.get("columns") or (features_num + features_cat)
        bad = [c for c in cols if c not in features_num + features_cat]
        if bad:
            raise DQError(f"Not feature columns: {', '.join(bad)}.", code="bad_columns")
        strat = corr.get("strategy", "random")
        if strat not in ("random", "columnwise"):
            raise DQError("Missing-value strategy must be 'random' or 'columnwise'.")
        c_out.update({"columns": cols, "strategy": strat})
    elif issue == "outliers":
        if not features_num:
            raise DQError("Outlier experiments need at least one numeric feature.", code="no_numeric")
        cols = corr.get("columns") or features_num
        bad = [c for c in cols if c not in features_num]
        if bad:
            raise DQError(f"Outliers can only be injected into numeric features; not numeric: {', '.join(bad)}.", code="bad_columns")
        method = corr.get("method", "extreme")
        magnitude = float(corr.get("magnitude", 5.0 if method == "extreme" else 3.0))
        c_out.update({"columns": cols, "method": method, "magnitude": magnitude})
    elif issue == "duplicates":
        dmode = corr.get("duplicate_mode", "mixed")
        if dmode not in DUPLICATE_MODES:
            raise DQError("Duplicate mode must be 'mixed' or 'exact'.", code="bad_mode")
        c_out.update({"duplicate_mode": dmode})
    elif issue == "mislabeled":
        pass
    else:
        c_out.update({"minority_class": None if corr.get("minority_class") in (None, "") else str(corr.get("minority_class"))})

    rem = dict(cfg.get("remediation") or {})
    rmethod = rem.get("method")
    if rmethod not in CATALOG[issue]:
        raise DQError(f"Choose a remediation technique for {issue}.", code="bad_remediation")
    r_out = {"method": rmethod, "params": method_params(issue, rmethod, rem.get("params"))}
    if issue == "outliers":
        rcols = rem.get("columns") or c_out["columns"]
        bad = [c for c in rcols if c not in features_num]
        if bad:
            raise DQError(f"Outlier remediation needs numeric columns; not numeric: {', '.join(bad)}.", code="bad_columns")
        r_out["columns"] = rcols

    split = dict(cfg.get("split") or {})
    test_size = float(split.get("test_size", 0.2))
    if not (0.1 <= test_size <= 0.5):
        raise DQError("Test size must be between 10% and 50%.", code="bad_split")
    seed = int(split.get("seed", 42))
    if not (0 <= seed <= 2**31 - 1):
        raise DQError("Random seed must be a non-negative integer.", code="bad_seed")
    repeats = int(cfg.get("repeats", 1))
    if not (1 <= repeats <= limits.max_repeats):
        raise DQError(f"Repeats must be between 1 and {limits.max_repeats}.", code="bad_repeats")

    labels = [c["label"] for c in tinfo.get("classes", [])]
    positive = cfg.get("positive_label")
    if task == "classification":
        if positive is None or str(positive) not in labels:
            # default positive class for binary problems: the minority class
            positive = labels[-1] if labels else None
        positive = str(positive)
    else:
        positive = None
    primary = cfg.get("primary_metric") or default_primary(task)
    if primary not in metric_info(task):
        raise DQError(f"Metric '{primary}' does not apply to {task}.", code="bad_metric")

    ex = dict(cfg.get("explain") or {})
    explain = {
        "enabled": bool(ex.get("enabled", True)),
        "rows": int(min(max(int(ex.get("rows", 100)), 10), limits.max_shap_rows)),
        "kernel_samples": int(min(max(int(ex.get("kernel_samples", 512)), 64), limits.max_kernel_samples)),
    }
    n_cells = len(df) * (len(features_num) + len(features_cat))
    if n_cells * repeats > limits.max_cells_for_experiment * 3:
        raise DQError("This dataset is too large for the requested number of repeats on this engine. Reduce repeats.",
                      code="too_large")
    return {
        "dataset_id": cfg.get("dataset_id"),
        "target": target,
        "task_type": task,
        "issue": issue,
        "corruption": c_out,
        "remediation": r_out,
        "model": {"name": model, "params": model_params},
        "split": {"test_size": test_size, "seed": seed, "stratified": task == "classification"},
        "repeats": repeats,
        "primary_metric": primary,
        "positive_label": positive,
        "explain": explain,
        "label": (cfg.get("label") or "").strip()[:120] or None,
        "study_id": cfg.get("study_id"),
    }


# ------------------------------------------------------------------ core

def _impute_natural(X_train, X_test, num_cols, cat_cols):
    info = {"cells_train": int(X_train.isna().sum().sum()), "cells_test": int(X_test.isna().sum().sum())}
    if info["cells_train"] == 0 and info["cells_test"] == 0:
        return X_train, X_test, info
    Xtr, Xte = X_train.copy(), X_test.copy()
    if num_cols:
        imp = SimpleImputer(strategy="median").fit(X_train[num_cols])
        Xtr[num_cols] = imp.transform(X_train[num_cols])
        Xte[num_cols] = imp.transform(X_test[num_cols])
    if cat_cols:
        imp = SimpleImputer(strategy="most_frequent").fit(X_train[cat_cols].astype(object))
        Xtr[cat_cols] = imp.transform(X_train[cat_cols].astype(object))
        Xte[cat_cols] = imp.transform(X_test[cat_cols].astype(object))
    info["method"] = "median (numeric) / most frequent (categorical), fitted on the training partition only"
    return Xtr, Xte, info


def _placeholder_fill(X, num_cols, cat_cols):
    Xp = X.copy()
    for c in num_cols:
        if c in Xp.columns:
            Xp[c] = Xp[c].fillna(MISSING_PLACEHOLDER_NUM)
    for c in cat_cols:
        if c in Xp.columns:
            Xp[c] = Xp[c].astype(object).where(Xp[c].notna(), MISSING_PLACEHOLDER_CAT)
    return Xp


def _fit_eval(cfg, X_tr, y_tr, X_te, y_te, num_cols, cat_cols, classes, seed):
    num = [c for c in num_cols if c in X_tr.columns]
    cat = [c for c in cat_cols if c in X_tr.columns]
    pipe = build_pipeline(cfg["model"]["name"], cfg["model"]["params"], seed, num, cat)
    t0 = time.perf_counter()
    try:
        pipe.fit(X_tr, y_tr)
    except ValueError as e:
        raise DQError(f"Model training failed: {str(e)[:300]}", code="training_failed")
    fit_ms = (time.perf_counter() - t0) * 1000
    Xte = X_te[num + cat]
    pred = pipe.predict(Xte)
    if cfg["task_type"] == "classification":
        scores, kind = score_outputs(pipe, Xte)
        ev = classification_metrics(y_te, pred, scores, classes, cfg["positive_label"], pipe.named_steps["model"].classes_)
        ev["score_kind"] = kind
    else:
        ev = regression_metrics(y_te, pred, seed=seed)
    ev["train_rows"] = int(len(X_tr))
    ev["features_used"] = len(num) + len(cat)
    ev["fit_ms"] = round(fit_ms, 1)
    if cfg["task_type"] == "classification":
        vc = pd.Series(y_tr).value_counts()
        ev["train_class_distribution"] = {c: int(vc.get(c, 0)) for c in classes}
    return pipe, pred, ev, num, cat


def run_once(cfg, X, y, prep, classes, seed, progress=None, want_models=False):
    num_cols, cat_cols = prep["numeric_features"], prep["categorical_features"]
    idx = np.arange(len(X))
    strat = y if cfg["task_type"] == "classification" else None
    try:
        tr_idx, te_idx = train_test_split(idx, test_size=cfg["split"]["test_size"], random_state=seed, stratify=strat)
    except ValueError as e:
        raise DQError(f"Could not split the data: {e}", code="split_failed")
    X_tr, X_te = X.iloc[tr_idx].reset_index(drop=True), X.iloc[te_idx].reset_index(drop=True)
    y_tr, y_te = y.iloc[tr_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True)
    X_tr, X_te, natural = _impute_natural(X_tr, X_te, num_cols, cat_cols)
    test_snapshot = (X_te.copy(), y_te.copy())

    rng = np.random.default_rng(seed)
    c = cfg["corruption"]
    issue = cfg["issue"]
    # ---- corruption (training data only)
    if c["mode"] == "none":
        X_co, y_co = X_tr.copy(), y_tr.copy()
        corr_report = {"issue": issue, "mode": "none", "note": "No corruption injected: the remediation is applied to the data's own (natural) quality problem."}
    elif issue == "missing":
        X_co, corr_report = inject_missing(X_tr, c["columns"], c["value"], c["strategy"], rng)
        y_co = y_tr.copy()
    elif issue == "imbalance":
        X_co, y_co, corr_report = inject_imbalance(X_tr, y_tr, c["minority_class"], c["value"], rng)
    elif issue == "duplicates":
        X_co, y_co, corr_report = inject_duplicates(X_tr, y_tr, c["value"], rng, c.get("duplicate_mode", "mixed"))
    elif issue == "mislabeled":
        X_co, y_co, corr_report = inject_mislabeled(X_tr, y_tr, c["value"], rng)
    else:
        X_co, corr_report = inject_outliers(X_tr, c["columns"], c["value"], c["magnitude"], c["method"], rng)
        y_co = y_tr.copy()
    corr_report["seed"] = seed
    if progress:
        progress("corrupted", "Corruption applied to the training partition")

    # ---- corrupted condition: untreated (missing cells get a naive placeholder so models can train)
    X_co_train = _placeholder_fill(X_co, num_cols, cat_cols) if issue == "missing" else X_co

    # ---- remediation (fitted on corrupted training data only)
    r = cfg["remediation"]
    if issue == "missing":
        X_re, y_re, rem_report = remediate_missing(X_co, y_co, r["method"], r["params"], num_cols, cat_cols, cfg["task_type"])
    elif issue == "imbalance":
        X_re, y_re, rem_report = remediate_imbalance(X_co, y_co, r["method"], r["params"], num_cols, cat_cols, seed)
    elif issue == "duplicates":
        X_re, y_re, rem_report = remediate_duplicates(X_co, y_co, r["method"], r["params"], num_cols, cat_cols, cfg["task_type"], seed=seed)
    elif issue == "mislabeled":
        X_re, y_re, rem_report = remediate_mislabeled(X_co, y_co, r["method"], r["params"], num_cols, cat_cols, cfg["task_type"], seed=seed)
    else:
        X_re, y_re, rem_report = remediate_outliers(X_co, y_co, r["method"], r["params"], r["columns"], cfg["task_type"], seed=seed)
    if progress:
        progress("remediated", "Remediation applied")

    # ---- train and evaluate the same model three times
    sets = {"baseline": (X_tr, y_tr), "corrupted": (X_co_train, y_co), "remediated": (X_re, y_re)}
    results, preds, pipes, cols = {}, {}, {}, {}
    for cond in CONDITIONS:
        Xc, yc = sets[cond]
        pipe, pred, ev, n_, c_ = _fit_eval(cfg, Xc, yc, X_te, y_te, num_cols, cat_cols, classes, seed)
        results[cond], preds[cond], pipes[cond], cols[cond] = ev, pred, pipe, (n_, c_)
        if progress:
            progress(f"trained_{cond}", f"{cond.capitalize()} model trained and evaluated")

    # the test partition must be byte-identical after all three conditions
    assert test_snapshot[0].equals(X_te) and test_snapshot[1].equals(y_te), "test partition was modified"
    out = {
        "seed": seed,
        "split": {"train_rows": int(len(tr_idx)), "test_rows": int(len(te_idx)), "test_fingerprint": fingerprint(np.sort(te_idx)),
                  "natural_missing": natural},
        "corruption": corr_report,
        "remediation": rem_report,
        "conditions": results,
        "y_test": y_te,
        "predictions": preds,
    }
    if want_models:
        out["_pipes"], out["_cols"], out["_train"], out["_X_test"] = pipes, cols, sets, X_te
    return out


def _per_row_tests(cfg, run):
    y = run["y_test"]
    P = run["predictions"]
    pairs = [("baseline", "corrupted"), ("corrupted", "remediated"), ("baseline", "remediated")]
    tests = []
    if cfg["task_type"] == "classification":
        for a, b in pairs:
            tests.append(mcnemar(y, P[a], P[b], a.capitalize(), b.capitalize()))
    else:
        yt = np.asarray(y, dtype=float)
        for a, b in pairs:
            ea, eb = np.abs(yt - P[a]), np.abs(yt - P[b])
            t = wilcoxon_paired(ea, eb, a.capitalize(), b.capitalize(), unit="absolute error per test row")
            tests.append(t)
    return adjust_family(tests)


def _repeat_tests(cfg, runs):
    metric = cfg["primary_metric"]
    vals = {c: [r["conditions"][c]["metrics"].get(metric) for r in runs] for c in CONDITIONS}
    n = len(runs)
    out = {"metric": metric, "n_runs": n, "values": vals, "tests": []}
    if n < 2:
        out["note"] = ("A single run cannot support a significance claim across random seeds. "
                       "Set repeats to 6 or more to enable the Wilcoxon signed-rank test across runs.")
        return out
    if any(v is None for vs in vals.values() for v in vs):
        out["note"] = f"{metric} is undefined in at least one run, so across-run tests are skipped."
        return out
    pairs = [("baseline", "corrupted"), ("corrupted", "remediated"), ("baseline", "remediated")]
    wil = [wilcoxon_paired(vals[a], vals[b], a.capitalize(), b.capitalize(), unit=f"{metric} per run") for a, b in pairs]
    tt = [paired_t(vals[a], vals[b], a.capitalize(), b.capitalize()) for a, b in pairs]
    out["tests"] = adjust_family(wil) + adjust_family(tt)
    if n < 6:
        out["note"] = (f"Only {n} runs. The Wilcoxon test cannot reach p < 0.05 with fewer than 6 non-zero paired differences, "
                       "so it is reported as not applicable; the paired t-test relies on a normality assumption that cannot be checked reliably with so few runs.")
    return out


def _aggregate(cfg, runs):
    agg = {}
    for cond in CONDITIONS:
        agg[cond] = {}
        for m in metric_info(cfg["task_type"]):
            vals = [r["conditions"][cond]["metrics"].get(m) for r in runs]
            vals = [v for v in vals if v is not None]
            if vals:
                agg[cond][m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                "median": float(np.median(vals)),
                                "min": float(np.min(vals)), "max": float(np.max(vals)), "n": len(vals)}
            else:
                agg[cond][m] = {"mean": None, "std": None, "n": 0}
    return agg


def run_experiment(df: pd.DataFrame, schema: list, cfg: dict, progress=None, limits=SERVER_LIMITS, browser=False):
    """Run a validated experiment config. Returns a JSON-safe result dict."""
    t0 = time.perf_counter()
    X, y, prep = prepare_xy(df, schema, cfg["target"], cfg["task_type"])
    classes = sorted(y.unique().tolist(), key=lambda v: (-(y == v).sum(), v)) if cfg["task_type"] == "classification" else None
    if classes:
        prep["classes"] = classes
        prep["class_counts"] = {c: int((y == c).sum()) for c in classes}
        prep["positive_label"] = cfg["positive_label"]

    def step(msg_key, msg):
        if progress:
            progress(msg_key, msg)

    runs = []
    first_models = None
    for r in range(cfg["repeats"]):
        seed = cfg["split"]["seed"] + r
        step("run", f"Run {r + 1} of {cfg['repeats']} (seed {seed})")
        run = run_once(cfg, X, y, prep, classes, seed, progress=progress if r == 0 else None, want_models=(r == 0))
        if r == 0:
            first_models = {k: run.pop(k) for k in ("_pipes", "_cols", "_train", "_X_test")}
        runs.append(run)

    first = runs[0]
    n_test = first["split"]["test_rows"]
    agg = _aggregate(cfg, runs)
    means = {c: {m: agg[c][m]["mean"] for m in agg[c]} for c in CONDITIONS}
    comparison = compare_conditions(cfg["task_type"], means, n_test)
    first_cmp = compare_conditions(cfg["task_type"], {c: first["conditions"][c]["metrics"] for c in CONDITIONS}, n_test)

    step("statistics", "Running statistical tests")
    statistics = {
        "per_row": {
            "description": ("McNemar's test on paired predictions for the same test rows (run 1)."
                            if cfg["task_type"] == "classification" else
                            "Wilcoxon signed-rank test on paired absolute errors for the same test rows (run 1)."),
            "tests": _per_row_tests(cfg, first),
            "caveat": "Test rows come from one split of one dataset; a significant result here says the two models behave "
                      "differently on these rows, not that the difference holds for other datasets or splits.",
        },
        "across_runs": _repeat_tests(cfg, runs),
        "alpha": 0.05,
        "correction": "Holm-Bonferroni within each family of three comparisons",
    }

    shap_out = {"enabled": cfg["explain"]["enabled"]}
    if cfg["explain"]["enabled"]:
        step("shap", "Computing SHAP explanations")
        X_te = first_models["_X_test"]
        n_req = min(cfg["explain"]["rows"], len(X_te))
        n_exp = n_req
        if MODELS[cfg["model"]["name"]]["family"] == "tree":
            models = [first_models["_pipes"][c].named_steps["model"] for c in CONDITIONS]
            n_exp = tree_rows_allowed(models, n_req, browser)
        order = np.random.default_rng(cfg["split"]["seed"]).permutation(len(X_te))
        sel = np.sort(order[:n_exp])
        shap_out.update({"rows_requested": int(n_req), "rows_explained": int(n_exp),
                         "row_selection": "random test rows (seeded), identical for all three conditions",
                         "conditions": {}})
        if n_exp < n_req:
            shap_out["rows_note"] = (f"Exact TreeSHAP on these forests is expensive; {n_exp} of the requested {n_req} rows were "
                                     "explained to stay within this engine's compute budget. Limit max_depth to explain more rows.")
        if n_exp < 5:
            shap_out["enabled"] = False
            shap_out["skipped_reason"] = ("The trained trees are too large for exact TreeSHAP within this engine's compute budget "
                                          "(fewer than 5 rows would fit). Set max_depth (e.g. 10) or use the local server, "
                                          "which uses the compiled shap library.")
        for cond in (CONDITIONS if n_exp >= 5 else ()):
            n_, c_ = first_models["_cols"][cond]
            Xtr = first_models["_train"][cond][0][n_ + c_]
            Xex = X_te.iloc[sel][n_ + c_].reset_index(drop=True)
            try:
                shap_out["conditions"][cond] = explain_condition(
                    first_models["_pipes"][cond], cfg["model"]["name"], cfg["task_type"], Xtr, Xex, n_, c_,
                    cfg["positive_label"], kernel_samples=cfg["explain"]["kernel_samples"], seed=cfg["split"]["seed"],
                    browser=browser)
            except DQError:
                raise
            except Exception as e:  # never hide a failure: report it
                shap_out["conditions"][cond] = {"skipped": True, "reason": f"SHAP failed: {str(e)[:200]}"}
        shap_out["notes"] = [
            "SHAP values describe how this trained model uses each feature for these test rows. They are not causal effects.",
            "Each model is explained relative to its own training data, so baseline / corrupted / remediated importances "
            "can be compared on the same original features.",
        ]

    # keep paired predictions of run 1 (small test sets only) for cross-experiment McNemar
    stored_preds = None
    if cfg["task_type"] == "classification" and n_test <= 5000:
        stored_preds = {"y_test": [str(v) for v in first["y_test"]],
                        **{c: [str(v) for v in first["predictions"][c]] for c in CONDITIONS}}

    for r in runs:
        r.pop("y_test", None)
        r.pop("predictions", None)

    result = {
        "status": "completed",
        "task_type": cfg["task_type"],
        "primary_metric": cfg["primary_metric"],
        "preparation": prep,
        "split": first["split"],
        "corruption": first["corruption"],
        "remediation": first["remediation"],
        "conditions": first["conditions"],
        "summary": agg,
        "comparison": comparison,
        "comparison_run1": first_cmp,
        "statistics": statistics,
        "shap": shap_out,
        "runs": [{"seed": r["seed"], "test_fingerprint": r["split"]["test_fingerprint"],
                  "metrics": {c: r["conditions"][c]["metrics"] for c in CONDITIONS},
                  "train_rows": {c: r["conditions"][c]["train_rows"] for c in CONDITIONS},
                  "corruption_cells": r["corruption"].get("cells_modified", r["corruption"].get("rows_removed"))}
                 for r in runs],
        "predictions_run1": stored_preds,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
        "versions": library_versions(),
        "finished_at": utcnow_iso(),
    }
    return jsonsafe(result)


def preview_corruption(df, schema, cfg, limits=SERVER_LIMITS):
    """Apply only the corruption step (first run) and summarise it - nothing is saved."""
    X, y, prep = prepare_xy(df, schema, cfg["target"], cfg["task_type"])
    classes = sorted(y.unique().tolist()) if cfg["task_type"] == "classification" else None
    seed = cfg["split"]["seed"]
    num_cols, cat_cols = prep["numeric_features"], prep["categorical_features"]
    idx = np.arange(len(X))
    tr_idx, te_idx = train_test_split(idx, test_size=cfg["split"]["test_size"], random_state=seed,
                                      stratify=y if classes else None)
    X_tr, X_te = X.iloc[tr_idx].reset_index(drop=True), X.iloc[te_idx].reset_index(drop=True)
    y_tr = y.iloc[tr_idx].reset_index(drop=True)
    X_tr, X_te, _ = _impute_natural(X_tr, X_te, num_cols, cat_cols)
    rng = np.random.default_rng(seed)
    c = cfg["corruption"]
    if c["mode"] == "none":
        return jsonsafe({"corruption": {"mode": "none"}, "train_rows": len(X_tr), "test_rows": len(X_te)})
    if cfg["issue"] == "missing":
        X_co, rep = inject_missing(X_tr, c["columns"], c["value"], c["strategy"], rng)
        y_co = y_tr
    elif cfg["issue"] == "imbalance":
        X_co, y_co, rep = inject_imbalance(X_tr, y_tr, c["minority_class"], c["value"], rng)
    elif cfg["issue"] == "duplicates":
        X_co, y_co, rep = inject_duplicates(X_tr, y_tr, c["value"], rng, c.get("duplicate_mode", "mixed"))
    elif cfg["issue"] == "mislabeled":
        X_co, y_co, rep = inject_mislabeled(X_tr, y_tr, c["value"], rng)
    else:
        X_co, rep = inject_outliers(X_tr, c["columns"], c["value"], c["magnitude"], c["method"], rng)
        y_co = y_tr
    out = {"corruption": rep, "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
           "before_sample": X_tr.head(8).to_dict(orient="records"), "after_sample": X_co.head(8).to_dict(orient="records")}
    if cfg["issue"] == "missing":
        r = cfg["remediation"]
        try:
            X_re, _, rrep = remediate_missing(X_co, y_co, r["method"], r["params"], num_cols, cat_cols, cfg["task_type"])
            out["remediation"] = rrep
            out["remediated_sample"] = X_re.head(8).to_dict(orient="records")
        except DQError as e:
            out["remediation_error"] = e.message
    elif cfg["issue"] == "imbalance":
        r = cfg["remediation"]
        try:
            _, _, rrep = remediate_imbalance(X_co, y_co, r["method"], r["params"], num_cols, cat_cols, seed)
            out["remediation"] = rrep
        except DQError as e:
            out["remediation_error"] = e.message
    elif cfg["issue"] == "duplicates":
        r = cfg["remediation"]
        try:
            X_re, _, rrep = remediate_duplicates(X_co, y_co, r["method"], r["params"], num_cols, cat_cols, cfg["task_type"], seed=seed)
            out["remediation"] = rrep
            out["remediated_sample"] = X_re.head(8).to_dict(orient="records")
        except DQError as e:
            out["remediation_error"] = e.message
    elif cfg["issue"] == "mislabeled":
        r = cfg["remediation"]
        try:
            X_re, _, rrep = remediate_mislabeled(X_co, y_co, r["method"], r["params"], num_cols, cat_cols, cfg["task_type"], seed=seed)
            out["remediation"] = rrep
            out["remediated_sample"] = X_re.head(8).to_dict(orient="records")
        except DQError as e:
            out["remediation_error"] = e.message
    else:
        r = cfg["remediation"]
        try:
            X_re, _, rrep = remediate_outliers(X_co, y_co, r["method"], r["params"], r["columns"], cfg["task_type"], seed=seed)
            out["remediation"] = rrep
            out["remediated_sample"] = X_re.head(8).to_dict(orient="records")
        except DQError as e:
            out["remediation_error"] = e.message
    return jsonsafe(out)
