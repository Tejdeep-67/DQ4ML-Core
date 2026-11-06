import numpy as np
import pandas as pd
import pytest

from dq4ml.quality import analyze
from dq4ml.quality.checks.target import confident_label_issues
from dq4ml.quality.core import DQ4MLError


def issues(rep, check, column=None):
    return [i for i in rep.issues if i["check"] == check and (column is None or i["column"] == column)]


def test_clean_data_scores_high_and_has_no_errors(clean_df):
    rep = analyze(clean_df, "label")
    assert rep.score >= 90
    assert not rep.by_severity("error")
    assert all(c["status"] == "ran" for c in rep.data["checks"] if c["name"] != "drift")


def test_missing_values_counted_exactly(clean_df):
    df = clean_df.copy()
    df.loc[:149, "a"] = np.nan  # 10% of one column
    rep = analyze(df, "label", checks=["missing_values"])
    col = [i for i in issues(rep, "missing_values", "a")][0]
    assert col["count"] == 150 and abs(col["fraction"] - 0.1) < 1e-9
    assert col["rows"][:3] == [0, 1, 2]
    assert rep.dimensions["completeness"] < 100


def test_missing_target_is_an_error(clean_df):
    df = clean_df.copy().astype({"label": float})
    df.loc[:50, "label"] = np.nan
    rep = analyze(df, "label", checks=["missing_values"])
    assert issues(rep, "missing_values", "label")[0]["severity"] == "error"


def test_disguised_missing_tokens_and_sentinels(clean_df):
    df = clean_df.copy()
    df.loc[:59, "color"] = "?"
    df.loc[60:119, "color"] = " N/A "
    df["age"] = np.random.default_rng(1).integers(18, 80, len(df)).astype(float)
    df.loc[:29, "age"] = -999
    rep = analyze(df, "label", checks=["disguised_missing"])
    c = issues(rep, "disguised_missing", "color")[0]
    assert c["count"] == 120
    s = issues(rep, "disguised_missing", "age")[0]
    assert s["count"] == 30 and s["details"]["placeholder"] == -999


def test_duplicates_and_conflicting_labels(clean_df):
    df = pd.concat([clean_df, clean_df.iloc[:30]], ignore_index=True)
    rep = analyze(df, "label", checks=["duplicates"])
    d = issues(rep, "duplicates")[0]
    assert d["count"] == 30 and d["rows"] == list(range(1500, 1530))
    df2 = clean_df.copy()
    twin = clean_df.iloc[:20].copy()
    twin["label"] = 1 - twin["label"]
    rep2 = analyze(pd.concat([df2, twin], ignore_index=True), "label", checks=["duplicates"])
    conflicts = [i for i in issues(rep2, "duplicates") if i["details"].get("kind") == "conflicting_labels"]
    assert conflicts and conflicts[0]["count"] == 40  # both members of each pair


def test_constant_and_identifier_columns(clean_df):
    df = clean_df.copy()
    df["const"] = 7
    df["row_id"] = np.arange(len(df))
    rep = analyze(df, "label", checks=["constant_columns"])
    assert issues(rep, "constant_columns", "const")[0]["severity"] == "warning"
    assert issues(rep, "constant_columns", "row_id")[0]["details"]["kind"] == "identifier"


def test_mixed_types_and_numbers_as_text(clean_df):
    df = clean_df.copy()
    df["price"] = df["b"].round(2).astype(str)
    mixed = df["c"].round(1).astype(str)
    mixed.iloc[:40] = "n.a."
    df["mixed"] = mixed
    rep = analyze(df, "label", checks=["mixed_types"])
    assert issues(rep, "mixed_types", "price")[0]["details"]["kind"] == "numbers_as_text"
    m = issues(rep, "mixed_types", "mixed")[0]
    assert m["count"] == 40


def test_inconsistent_categories(clean_df):
    df = clean_df.copy()
    df.loc[:99, "color"] = "RED"
    df.loc[100:199, "color"] = " red"
    rep = analyze(df, "label", checks=["inconsistent_categories"])
    i = issues(rep, "inconsistent_categories", "color")[0]
    assert any({"red", "RED", " red"} <= set(g) for g in i["details"]["groups"])


def test_outliers_found_with_recall_and_few_false_alarms(clean_df):
    df = clean_df.copy()
    idx = np.arange(0, 1500, 50)  # 30 rows
    df.loc[idx, "b"] = df["b"].mean() + 12 * df["b"].std()
    rep = analyze(df, "label", checks=["outliers"])
    hit = set(issues(rep, "outliers", "b")[0]["rows"])
    assert set(idx) <= hit
    assert len(hit - set(idx)) <= 3
    assert not issues(rep, "outliers", "a")  # clean gaussian column: no flags


def test_outliers_ignore_natural_skew_and_spikes():
    rng = np.random.default_rng(0)
    n = 5000
    df = pd.DataFrame({"income": rng.lognormal(10, 0.8, n), "hours": np.where(rng.uniform(size=n) < 0.5, 40, rng.normal(40, 12, n)),
                       "y": rng.integers(0, 2, n)})
    rep = analyze(df, "y", checks=["outliers"])
    flagged = {i["column"]: i["fraction"] for i in rep.issues if i["column"]}
    assert flagged.get("income", 0) < 0.01 and flagged.get("hours", 0) < 0.01


def test_class_balance(clean_df):
    df = clean_df.copy()
    df["label"] = (np.arange(len(df)) % 25 == 0).astype(int)
    rep = analyze(df, "label", checks=["class_balance"])
    i = issues(rep, "class_balance")[0]
    assert i["severity"] == "error" and i["details"]["imbalance_ratio"] > 20


def test_sample_size_small_table():
    df = pd.DataFrame({"x": np.arange(30.0), "y": np.arange(30) % 2})
    rep = analyze(df, "y", checks=["sample_size"])
    assert issues(rep, "sample_size")[0]["severity"] == "error"


def test_label_errors_recover_injected_noise(clean_df):
    rng = np.random.default_rng(7)
    df = clean_df.copy()
    flip = rng.choice(len(df), size=150, replace=False)  # 10% noise
    df.loc[flip, "label"] = 1 - df.loc[flip, "label"]
    rep = analyze(df, "label", checks=["label_errors"])
    found = set(issues(rep, "label_errors")[0]["rows"])
    flipped = set(int(i) for i in flip)
    tp = len(found & flipped)
    precision, recall = tp / len(found), tp / len(flipped)
    assert recall > 0.5 and precision > 0.5, (precision, recall)
    # the same table without noise raises far fewer flags
    clean = analyze(clean_df, "label", checks=["label_errors"])
    assert issues(clean, "label_errors")[0]["count"] < len(found) / 2


def test_confident_joint_threshold_logic():
    proba = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.05, 0.95]])
    labels = np.array([0, 1, 1, 0])  # rows 2 and 3 disagree with the model
    mask, best, margin, t = confident_label_issues(proba, labels, np.array([0, 1]))
    assert mask.tolist() == [False, False, True, True]
    assert best.tolist() == [0, 1, 0, 1] and (margin[mask] > 0).all()


def test_target_leakage_detected_for_derived_column(clean_df):
    df = clean_df.copy()
    df["leak"] = df["label"] * 3.0 + 1.0   # deterministic function of the label
    df["leak_text"] = np.where(df["label"] == 1, "paid", "unpaid")
    rep = analyze(df, "label", checks=["target_leakage"])
    cols = {i["column"] for i in rep.issues if i["severity"] == "error"}
    assert {"leak", "leak_text"} <= cols
    # honest features are not flagged
    assert "a" not in cols and "color" not in cols


def test_regression_leakage_and_task_inference():
    rng = np.random.default_rng(3)
    x = rng.normal(size=1200)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=1200)})
    df["y"] = 2 * x + rng.normal(0, 0.3, 1200)
    df["y_copy"] = df["y"] * 10
    rep = analyze(df, "y", checks=["target_leakage"])
    assert rep.data["dataset"]["task"] == "regression"
    assert any(i["column"] == "y_copy" and i["severity"] == "error" for i in rep.issues)


def test_redundant_features(clean_df):
    df = clean_df.copy()
    df["a2"] = df["a"] * 2 + 1
    rep = analyze(df, "label", checks=["redundant_features"])
    assert any(i["details"].get("a") == "a" and i["details"].get("b") == "a2" for i in rep.issues)


def test_drift_detects_shift_and_overlap(clean_df):
    train, test = clean_df.iloc[:900].copy(), clean_df.iloc[900:].copy()
    stable = analyze(test, "label", reference=train, checks=["drift"])
    assert stable.dimensions["drift"] > 90
    test["b"] = test["b"] + 4
    test.loc[test.index[:100], "color"] = "purple"
    shifted = analyze(test, "label", reference=train, checks=["drift"])
    cols = {i["column"] for i in shifted.issues if i["column"] and i["severity"] != "info"}
    assert {"b", "color"} <= cols
    assert shifted.dimensions["drift"] < 50
    both = analyze(pd.concat([train.iloc[:50], test.iloc[:200]]), "label", reference=train, checks=["drift"])
    assert any(i["details"].get("kind") == "row_overlap" and i["count"] >= 50 for i in both.issues)


def test_skipped_checks_are_reported_not_hidden(clean_df):
    rep = analyze(clean_df, None)
    status = {c["name"]: (c["status"], c["reason"]) for c in rep.data["checks"]}
    assert status["label_errors"] == ("skipped", "needs a target column")
    assert status["drift"] == ("skipped", "needs a reference table")
    assert rep.dimensions["label_quality"] is None and rep.dimensions["drift"] is None


def test_fast_mode_skips_model_checks(clean_df):
    rep = analyze(clean_df, "label", fast=True)
    status = {c["name"]: c["status"] for c in rep.data["checks"]}
    assert status["label_errors"] == status["target_leakage"] == "skipped"


def test_errors_on_bad_input(clean_df):
    with pytest.raises(DQ4MLError):
        analyze(clean_df, "nope")
    with pytest.raises(DQ4MLError):
        analyze(pd.DataFrame(), None)
    with pytest.raises(DQ4MLError):
        analyze(clean_df, "label", checks=["does_not_exist"])


def test_scoring_is_deterministic_and_bounded(clean_df):
    a = analyze(clean_df, "label", seed=1)
    b = analyze(clean_df, "label", seed=1)
    assert a.score == b.score and a.dimensions == b.dimensions
    assert all(v is None or 0 <= v <= 100 for v in a.dimensions.values())
    worse = clean_df.copy()
    worse.iloc[:, 0] = np.where(np.arange(len(worse)) % 2 == 0, np.nan, worse.iloc[:, 0])
    assert analyze(worse, "label").score < a.score


def test_report_json_roundtrip_and_markdown(clean_df, tmp_path):
    rep = analyze(clean_df, "label", name="demo")
    path = rep.save(tmp_path / "r.json")
    from dq4ml.quality import Report
    again = Report.load(path)
    assert again.score == rep.score and again.data["dataset"]["name"] == "demo"
    md = rep.to_markdown()
    assert "Data quality report: demo" in md and "| Dimension | Score |" in md


def test_datetime_bool_and_object_columns_do_not_crash():
    n = 300
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=n, freq="h"), "flag": rng.integers(0, 2, n).astype(bool),
                       "txt": rng.choice(["a", "b", None], n), "num": rng.normal(size=n), "y": rng.choice(["p", "q"], n)})
    rep = analyze(df, "y")
    assert not [c for c in rep.data["checks"] if c["status"] == "failed"], rep.data["checks"]


def test_sentinel_in_low_cardinality_column_and_weak_tokens_are_notes(clean_df):
    df = clean_df.copy()
    df["grade"] = np.random.default_rng(0).integers(1, 5, len(df)).astype(float)
    df.loc[:19, "grade"] = 9999
    df["other"] = np.where(np.arange(len(df)) % 3 == 0, "none", "yes")   # a legitimate category named "none"
    rep = analyze(df, "label", checks=["disguised_missing"])
    g = [i for i in rep.issues if i["column"] == "grade"][0]
    assert g["count"] == 20 and g["severity"] == "warning"
    o = [i for i in rep.issues if i["column"] == "other"][0]
    assert o["severity"] == "info" and o["penalty"] == 0
    assert rep.dimensions["completeness"] > 95
