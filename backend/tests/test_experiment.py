"""Spec 21.14 (reproducibility) and 21.15 (leakage prevention)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from dq4ml import experiment as ex
from dq4ml.schema import infer_schema

from .conftest import base_cfg


def _strip(r):
    r = dict(r["result"])
    for k in ("duration_ms", "finished_at"):
        r.pop(k, None)
    for c in r["conditions"].values():
        c.pop("fit_ms", None)
    return r


def test_same_config_same_results(service, cls_dataset):
    cfg = base_cfg(cls_dataset["id"], model={"name": "random_forest", "params": {"n_estimators": 20}}, repeats=2)
    a, b = service.run("ws", cfg), service.run("ws", cfg)
    assert _strip(a) == _strip(b)
    c = service.run("ws", {**cfg, "split": {"test_size": 0.25, "seed": 8}})
    assert _strip(c)["runs"][0]["test_fingerprint"] != _strip(a)["runs"][0]["test_fingerprint"]


def test_summary_reports_median_next_to_mean(service, cls_dataset):
    # one unusual split can dominate a mean (seen with OLS on California housing); the median is kept too
    r = service.run("ws", base_cfg(cls_dataset["id"], repeats=3))["result"]
    for cond in ("baseline", "corrupted", "remediated"):
        s = r["summary"][cond]["f1"]
        vals = [run["metrics"][cond]["f1"] for run in r["runs"]]
        assert s["median"] == pytest.approx(float(np.median(vals)))
        assert s["min"] <= s["median"] <= s["max"]


def test_all_conditions_share_the_clean_test_set(service, cls_dataset):
    r = service.run("ws", base_cfg(cls_dataset["id"], corruption={"severity": "high"}))["result"]
    n_test = r["split"]["test_rows"]
    for cond in ("baseline", "corrupted", "remediated"):
        cm = np.array(r["conditions"][cond]["confusion_matrix"]["matrix"])
        assert cm.sum() == n_test
    tests = r["statistics"]["per_row"]["tests"]
    assert all(t["n_test_rows"] == n_test for t in tests)


def test_resampling_only_touches_training_data(service, cls_dataset):
    cfg = base_cfg(cls_dataset["id"], issue="imbalance", corruption={"severity": "medium"},
                   remediation={"method": "smote"})
    r = service.run("ws", cfg)["result"]
    test_support = {}
    for cond in ("baseline", "corrupted", "remediated"):
        cm = np.array(r["conditions"][cond]["confusion_matrix"]["matrix"])
        test_support[cond] = cm.sum(axis=1).tolist()
    # identical test class counts for every condition, while training sizes differ
    assert test_support["baseline"] == test_support["corrupted"] == test_support["remediated"]
    tr = {c: r["conditions"][c]["train_rows"] for c in test_support}
    assert tr["corrupted"] < tr["baseline"] and tr["remediated"] > tr["corrupted"]
    dist = r["conditions"]["remediated"]["train_class_distribution"]
    assert len(set(dist.values())) == 1
    assert r["remediation"]["applied_to"].startswith("training partition only")


def test_preprocessing_is_fitted_on_training_rows_only(monkeypatch, cls_df):
    seen = []
    orig_fit = StandardScaler.fit

    def spy(self, X, y=None, **kw):
        seen.append(len(X))
        return orig_fit(self, X, y, **kw)

    monkeypatch.setattr(StandardScaler, "fit", spy)
    sch = infer_schema(cls_df)
    cfg = ex.normalize_config({"target": "label", "issue": "outliers", "remediation": {"method": "iqr_cap"},
                               "model": {"name": "logistic_regression"}, "split": {"test_size": 0.25, "seed": 1},
                               "explain": {"enabled": False}}, cls_df, sch)
    r = ex.run_experiment(cls_df, sch, cfg)
    n_train = r["split"]["train_rows"]
    assert seen and all(n <= n_train for n in seen)
    assert n_train + r["split"]["test_rows"] == len(cls_df)


def test_corruption_never_reaches_the_test_partition(cls_df, monkeypatch):
    sch = infer_schema(cls_df)
    cfg = ex.normalize_config({"target": "label", "issue": "missing", "corruption": {"severity": "high"},
                               "remediation": {"method": "mean"}, "model": {"name": "decision_tree"},
                               "explain": {"enabled": False}}, cls_df, sch)
    captured = {}
    orig = ex._fit_eval

    def spy(cfg_, X_tr, y_tr, X_te, y_te, *a, **k):
        captured.setdefault("test_nan", []).append(int(X_te.isna().sum().sum()))
        captured.setdefault("train_nan", []).append(int(X_tr.isna().sum().sum()))
        return orig(cfg_, X_tr, y_tr, X_te, y_te, *a, **k)

    monkeypatch.setattr(ex, "_fit_eval", spy)
    ex.run_experiment(cls_df, sch, cfg)
    assert captured["test_nan"] == [0, 0, 0]
    assert captured["train_nan"] == [0, 0, 0]   # corrupted condition uses an explicit placeholder


def test_target_is_never_a_feature(service, cls_dataset):
    r = service.run("ws", base_cfg(cls_dataset["id"]))["result"]
    feats = r["preparation"]["numeric_features"] + r["preparation"]["categorical_features"]
    assert "label" not in feats and "row_id" not in feats and "const" not in feats


def test_regression_experiment(service, reg_dataset):
    cfg = {"dataset_id": reg_dataset["id"], "target": "y", "issue": "outliers", "corruption": {"severity": "high"},
           "remediation": {"method": "iqr_cap"}, "model": {"name": "linear_regression"}, "repeats": 2,
           "explain": {"rows": 20}}
    r = service.run("ws", cfg)["result"]
    assert r["task_type"] == "regression" and r["primary_metric"] == "rmse"
    for cond in ("baseline", "corrupted", "remediated"):
        assert set(r["conditions"][cond]["metrics"]) == {"mae", "mse", "rmse", "r2"}
    assert r["statistics"]["per_row"]["tests"][0]["test"] == "Wilcoxon signed-rank"
    assert r["shap"]["conditions"]["baseline"]["exact"] is True


def test_imbalance_rejected_for_regression(service, reg_dataset):
    from dq4ml.errors import DQError
    with pytest.raises(DQError):
        service.run("ws", {"dataset_id": reg_dataset["id"], "target": "y", "issue": "imbalance",
                           "remediation": {"method": "smote"}, "model": {"name": "linear_regression"}})
