"""Comprehensive tests for paper-matched Controlled Experiments, XGBoost,
duplicates/mislabeled corruption & remediation, statistical comparisons, and quality API."""
import io
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from dq4ml.corruption import (
    PAPER_ISSUES,
    SEVERITY_PRESETS,
    inject_duplicates,
    inject_mislabeled,
    resolve_severity,
)
from dq4ml.models import PAPER_MODELS, build_pipeline
from dq4ml.paper_study import PAPER_METRICS, normalize_study_config, run_paper_study
from dq4ml.remediation import (
    CATALOG,
    PAPER_STRATEGIES,
    remediate_duplicates,
    remediate_mislabeled,
    remediate_outliers,
)
from dq4ml.schema import infer_schema


def _make_binary_df(n=240, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    x4 = rng.normal(0, 1, n)
    logits = 1.8 * x1 - 1.4 * x2 + 0.9 * x3 + rng.normal(0, 0.5, n)
    y = np.where(logits > 0, "positive", "negative")
    return pd.DataFrame({"f1": x1, "f2": x2, "f3": x3, "f4": x4, "target": y})


def _make_multiclass_df(n=270, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for cls_idx, label in enumerate(("alpha", "beta", "gamma")):
        c = n // 3
        a = rng.normal(cls_idx * 2.5, 0.8, c)
        b = rng.normal(-cls_idx * 1.5, 0.8, c)
        d = rng.normal(0, 1.0, c)
        for i in range(c):
            rows.append({"x1": a[i], "x2": b[i], "x3": d[i], "cls": label})
    return pd.DataFrame(rows)


def test_paper_constants_match_paper():
    assert set(PAPER_ISSUES) == {"missing", "outliers", "duplicates", "mislabeled"}
    assert list(PAPER_MODELS) == [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "svm",
        "xgboost",
    ]
    assert set(PAPER_METRICS) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    for issue in PAPER_ISSUES:
        assert set(SEVERITY_PRESETS[issue].keys()) == {"low", "medium", "high"}
        s1, s2 = PAPER_STRATEGIES[issue]
        assert s1 != s2
        assert s1 in CATALOG[issue] and s2 in CATALOG[issue]


def test_duplicates_injection_and_remediation():
    df = _make_binary_df(200, seed=10)
    X, y = df.drop(columns=["target"]), df["target"]
    rng = np.random.default_rng(42)
    X_deg, y_deg, rep = inject_duplicates(X, y, 0.20, rng, duplicate_mode="mixed")
    assert rep["duplicates_added"] == 40
    assert rep["exact_duplicates_added"] > 0
    assert rep["near_duplicates_added"] > 0
    assert len(X_deg) == 240

    X_s1, y_s1, r1 = remediate_duplicates(X_deg, y_deg, "exact_dedup", {}, ["f1", "f2", "f3", "f4"], [], "classification")
    X_s2, y_s2, r2 = remediate_duplicates(X_deg, y_deg, "near_dedup", {}, ["f1", "f2", "f3", "f4"], [], "classification")
    assert r1["exact_duplicates_removed"] >= rep["exact_duplicates_added"]
    assert r2["rows_removed"] >= r1["rows_removed"]
    assert len(X_s1) == len(y_s1) and len(X_s2) == len(y_s2)


def test_mislabeled_injection_and_remediation():
    df = _make_binary_df(240, seed=11)
    X, y = df.drop(columns=["target"]), df["target"]
    rng = np.random.default_rng(7)
    X_deg, y_deg, rep = inject_mislabeled(X, y, 0.15, rng)
    assert rep["rows_flipped"] == 36
    assert (y_deg != y).sum() == 36

    X_s1, y_s1, r1 = remediate_mislabeled(X_deg, y_deg, "conf_filter", {}, ["f1", "f2", "f3", "f4"], [], "classification", seed=7)
    X_s2, y_s2, r2 = remediate_mislabeled(X_deg, y_deg, "model_relabel", {}, ["f1", "f2", "f3", "f4"], [], "classification", seed=7)
    assert r1["rows_removed"] > 0
    assert len(X_s1) < len(X_deg)
    assert r2["rows_relabeled"] > 0
    assert len(X_s2) == len(X_deg)
    # Relabeling should recover label accuracy toward ground truth y
    acc_before = (y_deg == y).mean()
    acc_after = (y_s2 == y).mean()
    assert acc_after > acc_before


def test_isolation_forest_outlier_remediation():
    df = _make_binary_df(200, seed=12)
    X, y = df.drop(columns=["target"]), df["target"]
    X.iloc[:15, 0] = 999.0
    Xr, yr, rep = remediate_outliers(X, y, "iso_forest", {}, ["f1", "f2", "f3", "f4"], "classification", seed=42)
    assert rep["values_changed"] >= 15
    assert float(Xr["f1"].max()) < 100.0
    assert len(Xr) == len(X)


def test_xgboost_binary_and_multiclass():
    for df, target in ((_make_binary_df(160), "target"), (_make_multiclass_df(180), "cls")):
        X, y = df.drop(columns=[target]), df[target]
        pipe = build_pipeline("xgboost", {}, 42, list(X.columns), [])
        pipe.fit(X, y)
        preds = pipe.predict(X)
        proba = pipe.predict_proba(X)
        assert len(preds) == len(y)
        assert proba.shape == (len(y), y.nunique())
        assert set(preds).issubset(set(y.unique()))


@pytest.mark.parametrize("issue", PAPER_ISSUES)
def test_paper_study_all_four_issues_five_models(issue):
    df = _make_binary_df(220, seed=21)
    schema = infer_schema(df)
    cfg = normalize_study_config({
        "dataset_id": "synth",
        "target": "target",
        "issue": issue,
        "severity": "medium",
        "repeats": 3,
    }, df, schema)
    res = run_paper_study(df, schema, cfg)
    assert res["kind"] == "paper_study"
    assert res["split"]["test_untouched_verified"] is True
    for cond in ("clean", "degraded", "strategy_1", "strategy_2"):
        for metric in PAPER_METRICS:
            val = res["aggregate"][cond][metric]["mean"]
            assert val is not None and 0.0 <= val <= 1.0
    assert set(res["per_model"].keys()) == set(PAPER_MODELS)
    assert len(res["statistical_comparisons"]) == 8
    s1_vs_s2 = res["statistical_comparisons"][0]
    assert s1_vs_s2["alpha"] == 0.05
    assert "Strategy 1" in s1_vs_s2["comparison"] and "Strategy 2" in s1_vs_s2["comparison"]
    assert res["recommendation"]["recommended_key"] in ("strategy_1", "strategy_2")


def test_paper_study_multiclass_and_severity_sweep():
    df = _make_multiclass_df(240, seed=33)
    schema = infer_schema(df)
    cfg = normalize_study_config({
        "dataset_id": "mc",
        "target": "cls",
        "issue": "missing",
        "severity": "low",
        "models": ["logistic_regression", "random_forest", "xgboost"],
        "repeats": 2,
        "include_severity_sweep": True,
    }, df, schema)
    res = run_paper_study(df, schema, cfg)
    assert len(res["classes"]) == 3
    assert len(res["severity_sweep"]) == 3
    assert [s["severity"] for s in res["severity_sweep"]] == ["low", "medium", "high"]
    assert res["aggregate"]["clean"]["roc_auc"]["mean"] is not None


def test_api_study_and_quality_endpoints():
    client = TestClient(app)
    headers = {"X-Workspace-Id": "test-paper-study"}

    # Upload CSV
    df = _make_binary_df(200, seed=55)
    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    up = client.post("/api/datasets/upload", files={"file": ("synth.csv", buf, "text/csv")}, headers=headers)
    assert up.status_code == 201
    ds_id = up.json()["id"]

    # Meta exposes paper metadata
    meta = client.get("/api/meta", headers=headers).json()
    assert meta["paper_issues"] == ["missing", "outliers", "duplicates", "mislabeled"]
    assert "xgboost" in meta["paper_models"]
    assert "exact_dedup" in meta["remediation"]["duplicates"]
    assert "model_relabel" in meta["remediation"]["mislabeled"]

    # Quality Check endpoint
    qc = client.post(f"/api/datasets/{ds_id}/quality?target=target", headers=headers)
    assert qc.status_code == 200
    qc_data = qc.json()
    assert 0 <= qc_data["score"]["overall"] <= 100
    assert qc_data["markdown"]

    # Paper Study endpoint
    st = client.post("/api/experiments/study", json={
        "dataset_id": ds_id,
        "target": "target",
        "issue": "mislabeled",
        "severity": "medium",
        "models": ["logistic_regression", "decision_tree", "random_forest", "svm", "xgboost"],
        "repeats": 2,
    }, headers=headers)
    assert st.status_code == 201
    exp = st.json()
    assert exp["status"] == "completed"
    assert exp["result"]["kind"] == "paper_study"
    assert len(exp["result"]["per_model"]) == 5

    # Appears in History & reloads cleanly
    hist = client.get("/api/history", headers=headers).json()
    assert any(h["id"] == exp["id"] for h in hist)
    reloaded = client.get(f"/api/experiments/{exp['id']}/results", headers=headers).json()
    assert reloaded["id"] == exp["id"]
    assert reloaded["result"]["kind"] == "paper_study"

    # Cleanup test workspace
    client.delete("/api/history", headers=headers)
    client.delete(f"/api/datasets/{ds_id}", headers=headers)
