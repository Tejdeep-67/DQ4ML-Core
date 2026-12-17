"""Paper-matched Controlled Experiment Study runner.

Implements the exact evaluation protocol from:
  "Evaluating Data Quality Remediation for Machine Learning on Tabular Data"
  (Surya, Nelavalli, Kumar, Tejdeep — RVR & JC College of Engineering, Guntur).

For a given dataset, target, data quality issue Q in {missing, outliers, duplicates, mislabeled},
severity S in {low, medium, high}, two remediation strategies (Strategy 1, Strategy 2),
and the five classification models {Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost}:

For each repeat seed r = 0 .. R-1:
  1. Stratified train/test split (test split NEVER touched; verified byte-identical).
  2. Impute any pre-existing natural missing values strictly from train.
  3. Clean condition: train on D_clean_train.
  4. Degraded condition: D_deg = G(D_clean_train, Q, S) — applied to train ONLY.
  5. Strategy 1: D_s1 = R(D_deg, M_1) — fitted on D_deg ONLY.
  6. Strategy 2: D_s2 = R(D_deg, M_2) — fitted on D_deg ONLY.
  7. Train & evaluate each selected ML model on all four conditions against the SAME
     clean test partition using Accuracy, Precision, Recall, F1-score, and ROC-AUC.

Aggregates metrics across models and repeats (Tables II-V & VII), optionally computes
Low / Medium / High severity degradation curves (Table VI), runs paired statistical tests
at alpha = 0.05 (Table VIII: Strategy 1 vs Strategy 2, plus Clean vs Degraded and
Degraded vs S1/S2), and produces a data-driven remediation recommendation.
"""
import time

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.model_selection import train_test_split

from .corruption import (
    DUPLICATE_MODES,
    PAPER_ISSUES,
    SEVERITY_PRESETS,
    inject_duplicates,
    inject_mislabeled,
    inject_missing,
    inject_outliers,
    resolve_severity,
)
from .errors import DQError
from .experiment import _impute_natural, _placeholder_fill, library_versions
from .limits import SERVER_LIMITS
from .metrics import classification_metrics, score_outputs
from .models import MODELS, PAPER_MODELS, build_pipeline
from .recovery import compare_metric
from .remediation import (
    CATALOG,
    PAPER_STRATEGIES,
    method_params,
    remediate_duplicates,
    remediate_mislabeled,
    remediate_missing,
    remediate_outliers,
)
from .schema import analyze_target, prepare_xy
from .stats import ALPHA, interpret, paired_t, wilcoxon_paired
from .utils import fingerprint, jsonsafe, utcnow_iso

STUDY_CONDITIONS = ("clean", "degraded", "strategy_1", "strategy_2")
PAPER_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def normalize_study_config(cfg: dict, df: pd.DataFrame, schema: list, limits=SERVER_LIMITS) -> dict:
    """Validate a Controlled Experiment Study configuration and fill defaults."""
    if not isinstance(cfg, dict):
        raise DQError("Study configuration must be an object.")
    target = cfg.get("target")
    if not target:
        raise DQError("Select a target column.", code="no_target")
    tinfo = analyze_target(df, schema, target, "classification", limits)
    if not tinfo["valid"]:
        raise DQError(" ".join(tinfo["messages"]), code="invalid_target")
    if tinfo["task_type"] != "classification":
        raise DQError(
            "Controlled Experiments matching the paper require a classification target column.",
            code="invalid_target",
        )

    issue = cfg.get("issue", "missing")
    if issue not in PAPER_ISSUES:
        raise DQError(
            f"Choose one of the four paper data quality issues: {', '.join(PAPER_ISSUES)}.",
            code="bad_issue",
        )

    severity = str(cfg.get("severity", "medium")).lower()
    if severity not in ("low", "medium", "high"):
        raise DQError("Severity must be 'low', 'medium', or 'high'.", code="bad_severity")
    sev_value = resolve_severity(issue, severity)

    default_s1, default_s2 = PAPER_STRATEGIES[issue]
    s1 = cfg.get("strategy_1") or default_s1
    s2 = cfg.get("strategy_2") or default_s2
    if s1 not in CATALOG[issue]:
        raise DQError(f"Strategy 1 '{s1}' is not valid for {issue}.", code="bad_remediation")
    if s2 not in CATALOG[issue]:
        raise DQError(f"Strategy 2 '{s2}' is not valid for {issue}.", code="bad_remediation")
    if s1 == s2:
        raise DQError("Strategy 1 and Strategy 2 must be two different remediation methods.", code="bad_remediation")

    s1_params = method_params(issue, s1, cfg.get("strategy_1_params"))
    s2_params = method_params(issue, s2, cfg.get("strategy_2_params"))

    models = cfg.get("models") or list(PAPER_MODELS)
    if not isinstance(models, list) or not models:
        raise DQError("Select at least one classification model.", code="bad_model")
    clean_models = []
    for m in models:
        if m not in MODELS or MODELS[m]["task"] != "classification":
            raise DQError(f"'{m}' is not a valid classification model.", code="bad_model")
        if m not in clean_models:
            clean_models.append(m)

    features_num = [c["name"] for c in schema if c["role"] == "feature" and c["type"] == "numeric" and c["name"] != target]
    features_cat = [c["name"] for c in schema if c["role"] == "feature" and c["type"] == "categorical" and c["name"] != target]
    if issue == "outliers" and not features_num:
        raise DQError("Outlier experiments require at least one numeric feature column.", code="no_numeric")

    test_size = float(cfg.get("test_size", 0.2))
    if not (0.1 <= test_size <= 0.4):
        raise DQError("Test split size must be between 10% and 40%.", code="bad_split")

    seed = int(cfg.get("seed", 42))
    if not (0 <= seed <= 2**31 - 1):
        raise DQError("Random seed must be a non-negative integer.", code="bad_seed")

    repeats = int(cfg.get("repeats", 5))
    max_rep = min(10, limits.max_repeats)
    if not (2 <= repeats <= max_rep):
        raise DQError(f"Repeats must be between 2 and {max_rep} for paired statistical comparison.", code="bad_repeats")

    labels = [c["label"] for c in tinfo.get("classes", [])]
    positive = cfg.get("positive_label")
    if positive is None or str(positive) not in labels:
        positive = labels[-1] if labels else None
    positive = str(positive) if positive is not None else None

    primary = cfg.get("primary_metric") or "f1"
    if primary not in PAPER_METRICS:
        raise DQError(f"Primary metric must be one of {', '.join(PAPER_METRICS)}.", code="bad_metric")

    dup_mode = cfg.get("duplicate_mode", "mixed")
    if dup_mode not in DUPLICATE_MODES:
        dup_mode = "mixed"

    include_sweep = bool(cfg.get("include_severity_sweep", False))

    # Optional cap for very large datasets so 5 models x 4 conditions x 5 repeats stays responsive
    max_rows = int(cfg.get("max_rows") or (2500 if len(df) > 2500 else len(df)))
    max_rows = max(50, min(len(df), max_rows))

    return {
        "kind": "paper_study",
        "dataset_id": cfg.get("dataset_id"),
        "target": target,
        "task_type": "classification",
        "issue": issue,
        "severity": severity,
        "severity_value": sev_value,
        "duplicate_mode": dup_mode,
        "strategy_1": {"method": s1, "label": CATALOG[issue][s1]["label"], "params": s1_params},
        "strategy_2": {"method": s2, "label": CATALOG[issue][s2]["label"], "params": s2_params},
        "models": clean_models,
        "split": {"test_size": test_size, "seed": seed, "stratified": True},
        "repeats": repeats,
        "primary_metric": primary,
        "positive_label": positive,
        "include_severity_sweep": include_sweep,
        "max_rows": max_rows,
        "label": (cfg.get("label") or "").strip()[:120] or None,
        "study_id": cfg.get("study_id"),
        # Fields mirrored for ExperimentRow compatibility
        "corruption": {"mode": "inject", "severity": severity, "value": sev_value},
        "remediation": {"method": f"{s1} vs {s2}"[:40]},
        "model": {"name": f"{len(clean_models)}-model suite" if len(clean_models) > 1 else clean_models[0]},
    }


def _degrade(issue, X_tr, y_tr, rate, num_cols, cat_cols, rng, duplicate_mode="mixed"):
    if issue == "missing":
        cols = num_cols + cat_cols
        X_co, rep = inject_missing(X_tr, cols, rate, "random", rng)
        return X_co, y_tr.copy(), rep
    if issue == "outliers":
        X_co, rep = inject_outliers(X_tr, num_cols, rate, 5.0, "extreme", rng)
        return X_co, y_tr.copy(), rep
    if issue == "duplicates":
        return inject_duplicates(X_tr, y_tr, rate, rng, duplicate_mode=duplicate_mode)
    if issue == "mislabeled":
        return inject_mislabeled(X_tr, y_tr, rate, rng)
    raise DQError(f"Unsupported issue '{issue}'.", code="bad_issue")


def _remediate(issue, X_co, y_co, method, params, num_cols, cat_cols, seed):
    if issue == "missing":
        return remediate_missing(X_co, y_co, method, params, num_cols, cat_cols, "classification")
    if issue == "outliers":
        return remediate_outliers(X_co, y_co, method, params, num_cols, "classification", seed=seed)
    if issue == "duplicates":
        return remediate_duplicates(X_co, y_co, method, params, num_cols, cat_cols, "classification", seed=seed)
    if issue == "mislabeled":
        return remediate_mislabeled(X_co, y_co, method, params, num_cols, cat_cols, "classification", seed=seed)
    raise DQError(f"Unsupported issue '{issue}'.", code="bad_issue")


def _eval_model(model_name, X_tr, y_tr, X_te, y_te, num_cols, cat_cols, classes, positive_label, seed):
    num = [c for c in num_cols if c in X_tr.columns]
    cat = [c for c in cat_cols if c in X_tr.columns]
    if not num and not cat:
        raise DQError("No feature columns remain after remediation.", code="no_features")
    pipe = build_pipeline(model_name, {}, seed, num, cat)
    t0 = time.perf_counter()
    pipe.fit(X_tr[num + cat], y_tr)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    Xte = X_te[num + cat]
    pred = pipe.predict(Xte)
    scores, kind = score_outputs(pipe, Xte)
    ev = classification_metrics(y_te, pred, scores, classes, positive_label, pipe.named_steps["model"].classes_)
    return {
        "metrics": {m: ev["metrics"].get(m) for m in PAPER_METRICS},
        "fit_ms": round(fit_ms, 1),
        "train_rows": int(len(X_tr)),
    }


def _paired_comparison(vals_a, vals_b, label_a, label_b, metric_name, unit):
    """Paired t-test + Wilcoxon signed-rank + 95% CI at alpha = 0.05."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    diff = b - a
    n = int(len(diff))
    mean_a = float(np.mean(a)) if n else None
    mean_b = float(np.mean(b)) if n else None
    mean_diff = float(np.mean(diff)) if n else None
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0

    ci95 = None
    if n > 1 and std_diff > 0:
        se = std_diff / np.sqrt(n)
        tcrit = float(sp_stats.t.ppf(1.0 - ALPHA / 2.0, df=n - 1))
        ci95 = [float(mean_diff - tcrit * se), float(mean_diff + tcrit * se)]
    elif n > 1:
        ci95 = [float(mean_diff), float(mean_diff)]

    t_res = interpret(paired_t(a, b, label_a, label_b), alpha=ALPHA, adjusted_key="p_value")
    w_res = interpret(wilcoxon_paired(a, b, label_a, label_b, unit=unit), alpha=ALPHA, adjusted_key="p_value")

    # Select primary p-value honestly: Wilcoxon when normality fails and n >= 6, else paired t-test
    if w_res.get("applicable") and t_res.get("applicable") and not t_res.get("normality_ok", True) and n >= 6:
        primary_test = "wilcoxon"
        p_val = w_res["p_value"]
    elif t_res.get("applicable"):
        primary_test = "paired_t"
        p_val = t_res["p_value"]
    elif w_res.get("applicable"):
        primary_test = "wilcoxon"
        p_val = w_res["p_value"]
    else:
        primary_test = "none"
        p_val = None

    significant = bool(p_val is not None and p_val < ALPHA)
    winner = None
    if mean_diff is not None:
        if mean_diff > 1e-6:
            winner = label_b
        elif mean_diff < -1e-6:
            winner = label_a
        else:
            winner = "Tie"

    return {
        "comparison": f"{label_a} vs {label_b}",
        "label_a": label_a,
        "label_b": label_b,
        "metric": metric_name,
        "n_pairs": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "ci95": ci95,
        "alpha": ALPHA,
        "primary_test": primary_test,
        "p_value": p_val,
        "significant": significant,
        "winner": winner,
        "paired_t": t_res,
        "wilcoxon": w_res,
        "verdict": (
            f"Statistically significant (p = {p_val:.4f} < {ALPHA}): {winner} outperforms by {abs(mean_diff)*100:.2f} pp."
            if significant and p_val is not None and mean_diff is not None
            else (
                f"Not statistically significant (p = {p_val:.4f} >= {ALPHA}): observed difference is {abs(mean_diff)*100:.2f} pp."
                if p_val is not None and mean_diff is not None
                else "Insufficient variation or sample pairs for a significance test."
            )
        ),
    }


def _agg_metrics(records):
    """Mean and sample std across a list of metric dicts."""
    out = {}
    for m in PAPER_METRICS:
        vals = [r[m] for r in records if r.get(m) is not None and np.isfinite(r[m])]
        if vals:
            out[m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n": len(vals),
            }
        else:
            out[m] = {"mean": None, "std": None, "n": 0}
    return out


def run_paper_study(df: pd.DataFrame, schema: list, cfg: dict, limits=SERVER_LIMITS, progress=None) -> dict:
    """Execute a complete paper-matched Controlled Experiment Study."""
    t0 = time.perf_counter()
    X, y, prep = prepare_xy(df, schema, cfg["target"], "classification")
    classes = sorted(y.unique().tolist())
    num_cols, cat_cols = prep["numeric_features"], prep["categorical_features"]

    # Deterministic stratified subsample if dataset exceeds max_rows (disclosed honestly)
    subsampled = False
    if len(X) > cfg["max_rows"]:
        idx_sub, _ = train_test_split(
            np.arange(len(X)),
            train_size=cfg["max_rows"],
            random_state=cfg["split"]["seed"],
            stratify=y,
        )
        X = X.iloc[idx_sub].reset_index(drop=True)
        y = y.iloc[idx_sub].reset_index(drop=True)
        subsampled = True

    issue = cfg["issue"]
    rate = cfg["severity_value"]
    s1_cfg = cfg["strategy_1"]
    s2_cfg = cfg["strategy_2"]
    models = cfg["models"]
    repeats = cfg["repeats"]
    base_seed = cfg["split"]["seed"]

    # per_model_runs[model][cond] = list of metric dicts across repeats
    per_model_runs = {m: {c: [] for c in STUDY_CONDITIONS} for m in models}
    repeat_summaries = []
    first_corr_report = None
    first_s1_report = None
    first_s2_report = None
    natural_info = None
    split_info = None

    total_steps = repeats * len(models)
    done_steps = 0

    for r_idx in range(repeats):
        seed = base_seed + r_idx
        rng = np.random.default_rng(seed)
        idx = np.arange(len(X))
        tr_idx, te_idx = train_test_split(
            idx, test_size=cfg["split"]["test_size"], random_state=seed, stratify=y
        )
        X_tr, X_te = X.iloc[tr_idx].reset_index(drop=True), X.iloc[te_idx].reset_index(drop=True)
        y_tr, y_te = y.iloc[tr_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True)
        X_tr, X_te, nat = _impute_natural(X_tr, X_te, num_cols, cat_cols)
        test_snap = (X_te.copy(), y_te.copy())

        if r_idx == 0:
            natural_info = nat
            split_info = {
                "train_rows": int(len(tr_idx)),
                "test_rows": int(len(te_idx)),
                "test_fingerprint": fingerprint(np.sort(te_idx)),
                "stratified": True,
                "test_untouched_verified": True,
            }

        # 1. Degrade training split ONLY
        X_co, y_co, corr_rep = _degrade(
            issue, X_tr, y_tr, rate, num_cols, cat_cols, rng, duplicate_mode=cfg["duplicate_mode"]
        )
        X_co_train = _placeholder_fill(X_co, num_cols, cat_cols) if issue == "missing" else X_co

        # 2. Apply Strategy 1 and Strategy 2 STRICTLY to degraded training split
        X_s1, y_s1, s1_rep = _remediate(issue, X_co, y_co, s1_cfg["method"], s1_cfg["params"], num_cols, cat_cols, seed)
        X_s2, y_s2, s2_rep = _remediate(issue, X_co, y_co, s2_cfg["method"], s2_cfg["params"], num_cols, cat_cols, seed)

        if r_idx == 0:
            first_corr_report = corr_rep
            first_s1_report = s1_rep
            first_s2_report = s2_rep

        cond_sets = {
            "clean": (X_tr, y_tr),
            "degraded": (X_co_train, y_co),
            "strategy_1": (X_s1, y_s1),
            "strategy_2": (X_s2, y_s2),
        }

        rep_row = {"seed": seed, "models": {}}
        for m in models:
            rep_row["models"][m] = {}
            for cond in STUDY_CONDITIONS:
                Xc, yc = cond_sets[cond]
                ev = _eval_model(
                    m, Xc, yc, X_te, y_te, num_cols, cat_cols, classes, cfg["positive_label"], seed
                )
                per_model_runs[m][cond].append(ev["metrics"])
                rep_row["models"][m][cond] = ev["metrics"]
            done_steps += 1
            if progress:
                progress(
                    f"r{r_idx+1}_{m}",
                    f"Repeat {r_idx+1}/{repeats} · {MODELS[m]['label']} ({done_steps}/{total_steps})",
                )

        # Verify byte-identical untouched test partition
        assert test_snap[0].equals(X_te) and test_snap[1].equals(y_te), "Test partition was modified!"
        repeat_summaries.append(rep_row)

    # ---- Aggregate across all models & repeats (Tables II-V)
    aggregate = {}
    for cond in STUDY_CONDITIONS:
        all_recs = [rec for m in models for rec in per_model_runs[m][cond]]
        aggregate[cond] = _agg_metrics(all_recs)

    # ---- Per-model breakdown (Table VII)
    per_model = {}
    for m in models:
        per_model[m] = {
            "label": MODELS[m]["label"],
            "conditions": {cond: _agg_metrics(per_model_runs[m][cond]) for cond in STUDY_CONDITIONS},
        }
        # Per-model recovery for S1 and S2 on primary metric
        pm = cfg["primary_metric"]
        b_v = per_model[m]["conditions"]["clean"][pm]["mean"]
        d_v = per_model[m]["conditions"]["degraded"][pm]["mean"]
        s1_v = per_model[m]["conditions"]["strategy_1"][pm]["mean"]
        s2_v = per_model[m]["conditions"]["strategy_2"][pm]["mean"]
        per_model[m]["recovery"] = {
            "strategy_1": compare_metric(pm, "classification", b_v, d_v, s1_v, split_info["test_rows"])["recovery"],
            "strategy_2": compare_metric(pm, "classification", b_v, d_v, s2_v, split_info["test_rows"])["recovery"],
        }
        per_model[m]["degradation_drop"] = (b_v - d_v) if (b_v is not None and d_v is not None) else None

    # ---- Recovery summary on aggregate metrics
    pm = cfg["primary_metric"]
    recovery_summary = {}
    for m_key in PAPER_METRICS:
        b_v = aggregate["clean"][m_key]["mean"]
        d_v = aggregate["degraded"][m_key]["mean"]
        s1_v = aggregate["strategy_1"][m_key]["mean"]
        s2_v = aggregate["strategy_2"][m_key]["mean"]
        recovery_summary[m_key] = {
            "clean": b_v,
            "degraded": d_v,
            "strategy_1": s1_v,
            "strategy_2": s2_v,
            "degradation_delta": (d_v - b_v) if (b_v is not None and d_v is not None) else None,
            "s1_gain": (s1_v - d_v) if (s1_v is not None and d_v is not None) else None,
            "s2_gain": (s2_v - d_v) if (s2_v is not None and d_v is not None) else None,
            "s1_recovery": compare_metric(m_key, "classification", b_v, d_v, s1_v, split_info["test_rows"])["recovery"],
            "s2_recovery": compare_metric(m_key, "classification", b_v, d_v, s2_v, split_info["test_rows"])["recovery"],
        }

    # ---- Valid Statistical Comparisons (alpha = 0.05) across paired (model, repeat) runs
    # Pairs align identical (model, seed, test split) observations — strictly paired!
    def _flat_pairs(cond_a, cond_b, metric_key):
        va, vb = [], []
        for m in models:
            for r_i in range(repeats):
                va.append(per_model_runs[m][cond_a][r_i].get(metric_key))
                vb.append(per_model_runs[m][cond_b][r_i].get(metric_key))
        return va, vb

    stat_comparisons = []
    for metric_key in ("f1", "accuracy"):
        for ca, cb, la, lb in (
            ("strategy_1", "strategy_2", f"Strategy 1 ({s1_cfg['label']})", f"Strategy 2 ({s2_cfg['label']})"),
            ("clean", "degraded", "Clean Baseline", "Degraded"),
            ("degraded", "strategy_1", "Degraded", f"Strategy 1 ({s1_cfg['label']})"),
            ("degraded", "strategy_2", "Degraded", f"Strategy 2 ({s2_cfg['label']})"),
        ):
            va, vb = _flat_pairs(ca, cb, metric_key)
            stat_comparisons.append(
                _paired_comparison(va, vb, la, lb, metric_key, f"{metric_key} per (model, repeat) pair")
            )

    # Per-model S1 vs S2 paired tests on primary metric (n = repeats)
    per_model_stats = {}
    for m in models:
        va = [rec.get(pm) for rec in per_model_runs[m]["strategy_1"]]
        vb = [rec.get(pm) for rec in per_model_runs[m]["strategy_2"]]
        per_model_stats[m] = _paired_comparison(
            va, vb, s1_cfg["label"], s2_cfg["label"], pm, f"{pm} per repeat for {MODELS[m]['label']}"
        )

    # ---- Optional Low / Medium / High Severity Degradation Curve (Table VI)
    severity_sweep = []
    if cfg["include_severity_sweep"]:
        sweep_repeats = min(3, repeats)
        for sev_name in ("low", "medium", "high"):
            if progress:
                progress(f"sweep_{sev_name}", f"Severity sweep: {sev_name.capitalize()} ({int(SEVERITY_PRESETS[issue][sev_name]*100)}%)")
            s_rate = SEVERITY_PRESETS[issue][sev_name]
            deg_recs, s1_recs, s2_recs = [], [], []
            for r_i in range(sweep_repeats):
                s_seed = base_seed + r_i
                rng = np.random.default_rng(s_seed)
                tr_i, te_i = train_test_split(np.arange(len(X)), test_size=cfg["split"]["test_size"], random_state=s_seed, stratify=y)
                Xtr, Xte = X.iloc[tr_i].reset_index(drop=True), X.iloc[te_i].reset_index(drop=True)
                ytr, yte = y.iloc[tr_i].reset_index(drop=True), y.iloc[te_i].reset_index(drop=True)
                Xtr, Xte, _ = _impute_natural(Xtr, Xte, num_cols, cat_cols)
                Xco, yco, _ = _degrade(issue, Xtr, ytr, s_rate, num_cols, cat_cols, rng, cfg["duplicate_mode"])
                Xco_t = _placeholder_fill(Xco, num_cols, cat_cols) if issue == "missing" else Xco
                Xs1, ys1, _ = _remediate(issue, Xco, yco, s1_cfg["method"], s1_cfg["params"], num_cols, cat_cols, s_seed)
                Xs2, ys2, _ = _remediate(issue, Xco, yco, s2_cfg["method"], s2_cfg["params"], num_cols, cat_cols, s_seed)
                for m in models:
                    deg_recs.append(_eval_model(m, Xco_t, yco, Xte, yte, num_cols, cat_cols, classes, cfg["positive_label"], s_seed)["metrics"])
                    s1_recs.append(_eval_model(m, Xs1, ys1, Xte, yte, num_cols, cat_cols, classes, cfg["positive_label"], s_seed)["metrics"])
                    s2_recs.append(_eval_model(m, Xs2, ys2, Xte, yte, num_cols, cat_cols, classes, cfg["positive_label"], s_seed)["metrics"])
            severity_sweep.append({
                "severity": sev_name,
                "rate": s_rate,
                "degraded": _agg_metrics(deg_recs),
                "strategy_1": _agg_metrics(s1_recs),
                "strategy_2": _agg_metrics(s2_recs),
            })

    # ---- Data-driven Recommendation
    s1_vs_s2_f1 = stat_comparisons[0]
    s1_mean = aggregate["strategy_1"][pm]["mean"] or 0.0
    s2_mean = aggregate["strategy_2"][pm]["mean"] or 0.0
    deg_mean = aggregate["degraded"][pm]["mean"] or 0.0
    clean_mean = aggregate["clean"][pm]["mean"] or 0.0
    best_key = "strategy_2" if s2_mean >= s1_mean else "strategy_1"
    best_cfg = s2_cfg if best_key == "strategy_2" else s1_cfg
    best_rec = recovery_summary[pm]["s2_recovery"] if best_key == "strategy_2" else recovery_summary[pm]["s1_recovery"]

    # Most sensitive & most resilient model (by degradation drop on primary metric)
    drops = [(m, per_model[m]["degradation_drop"] or 0.0) for m in models]
    most_sensitive = max(drops, key=lambda kv: kv[1])[0]
    most_resilient = min(drops, key=lambda kv: kv[1])[0]

    sig_text = (
        f"The advantage over the alternative strategy is statistically significant (p = {s1_vs_s2_f1['p_value']:.4f} < {ALPHA})."
        if s1_vs_s2_f1["significant"] and s1_vs_s2_f1["p_value"] is not None
        else (
            f"The difference between Strategy 1 and Strategy 2 did not reach statistical significance at alpha = {ALPHA} (p = {s1_vs_s2_f1['p_value']:.4f})."
            if s1_vs_s2_f1["p_value"] is not None
            else "Both strategies achieved nearly identical scores."
        )
    )
    rec_pct_val = best_rec.get("value")
    rec_phrase = f"recovering {rec_pct_val:.1f}% of the lost {pm.upper()}" if rec_pct_val is not None else f"improving {pm.upper()} by {(max(s1_mean, s2_mean) - deg_mean)*100:+.2f} pp"
    recommendation = {
        "recommended_key": best_key,
        "recommended_method": best_cfg["method"],
        "recommended_label": best_cfg["label"],
        "statistically_significant": s1_vs_s2_f1["significant"],
        "s1_vs_s2_p_value": s1_vs_s2_f1["p_value"],
        "most_sensitive_model": MODELS[most_sensitive]["label"],
        "most_resilient_model": MODELS[most_resilient]["label"],
        "summary": (
            f"Recommended: {best_cfg['label']} ({'Strategy 2' if best_key == 'strategy_2' else 'Strategy 1'}), "
            f"{rec_phrase} ({deg_mean*100:.2f}% -> {max(s1_mean, s2_mean)*100:.2f}% vs {clean_mean*100:.2f}% clean). "
            f"{sig_text} Most sensitive model: {MODELS[most_sensitive]['label']}; most resilient: {MODELS[most_resilient]['label']}."
        ),
    }

    # Populate top-level `comparison` key matching ExperimentRow expectations for History compatibility
    comparison_compat = {
        pm: {
            "baseline": clean_mean,
            "corrupted": deg_mean,
            "remediated": max(s1_mean, s2_mean),
            "recovery": best_rec,
        }
    }

    result = {
        "kind": "paper_study",
        "config": cfg,
        "primary_metric": pm,
        "classes": classes,
        "positive_label": cfg["positive_label"],
        "data_preparation": {**prep, "rows_evaluated": int(len(X)), "subsampled": subsampled},
        "split": split_info,
        "natural_missing": natural_info,
        "corruption_report": first_corr_report,
        "remediation_reports": {"strategy_1": first_s1_report, "strategy_2": first_s2_report},
        "aggregate": aggregate,
        "per_model": per_model,
        "recovery": recovery_summary,
        "comparison": comparison_compat,
        "statistical_comparisons": stat_comparisons,
        "per_model_stats": per_model_stats,
        "severity_sweep": severity_sweep,
        "recommendation": recommendation,
        "repeats": repeat_summaries,
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "versions": library_versions(),
        "finished_at": utcnow_iso(),
    }
    return jsonsafe(result)
