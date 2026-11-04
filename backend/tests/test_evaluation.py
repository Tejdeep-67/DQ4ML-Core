"""Spec 21.12-21.13: classification and regression evaluation, recovery maths."""
import numpy as np
import pytest
from sklearn import metrics as skm

from dq4ml.metrics import classification_metrics, regression_metrics
from dq4ml.recovery import compare_metric


def test_classification_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.choice(["a", "b"], 200)
    p = np.where(rng.uniform(size=200) < 0.8, y, np.where(y == "a", "b", "a"))
    score = np.column_stack([rng.uniform(size=200), rng.uniform(size=200)])
    ev = classification_metrics(y, p, score, ["a", "b"], "b", np.array(["a", "b"]))
    m = ev["metrics"]
    assert m["accuracy"] == pytest.approx(skm.accuracy_score(y, p))
    assert m["f1"] == pytest.approx(skm.f1_score(y, p, pos_label="b"))
    assert m["precision"] == pytest.approx(skm.precision_score(y, p, pos_label="b"))
    assert m["roc_auc"] == pytest.approx(skm.roc_auc_score(y == "b", score[:, 1]))
    assert np.array(ev["confusion_matrix"]["matrix"]).sum() == 200


def test_single_class_prediction_is_explained():
    y = np.array(["a"] * 30 + ["b"] * 10)
    p = np.array(["a"] * 40)
    ev = classification_metrics(y, p, None, ["a", "b"], "b", np.array(["a", "b"]))
    assert ev["metrics"]["precision"] == 0.0 and ev["metrics"]["recall"] == 0.0
    assert any("only class" in n for n in ev["notes"])
    assert ev["metrics"]["roc_auc"] is None


def test_multiclass_macro():
    y = np.array(list("abc") * 20)
    p = np.array(list("abb") * 20)
    ev = classification_metrics(y, p, None, ["a", "b", "c"], "c", np.array(list("abc")))
    assert ev["metrics"]["f1"] == pytest.approx(skm.f1_score(y, p, average="macro"))
    assert "macro" in ev["averaging"]


def test_regression_metrics():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.5, 2.0, 2.0, 5.0])
    m = regression_metrics(y, p)["metrics"]
    assert m["mae"] == pytest.approx(0.625)
    assert m["mse"] == pytest.approx((0.25 + 0 + 1 + 1) / 4)
    assert m["rmse"] == pytest.approx(np.sqrt(m["mse"]))
    assert m["r2"] == pytest.approx(skm.r2_score(y, p))


def test_recovery_formula_higher_is_better():
    c = compare_metric("accuracy", "classification", 0.90, 0.80, 0.85, n_test=200)
    assert c["recovery"]["value"] == pytest.approx(50.0) and c["recovery"]["status"] == "partial"
    c = compare_metric("accuracy", "classification", 0.90, 0.80, 0.95, n_test=200)
    assert c["recovery"]["status"] == "exceeded_baseline"
    c = compare_metric("accuracy", "classification", 0.90, 0.80, 0.75, n_test=200)
    assert c["recovery"]["status"] == "harmful" and c["recovery"]["value"] < 0


def test_recovery_formula_lower_is_better():
    c = compare_metric("rmse", "regression", 1.0, 2.0, 1.25, n_test=100)
    assert c["recovery"]["value"] == pytest.approx(75.0)


def test_recovery_not_shown_when_misleading():
    c = compare_metric("accuracy", "classification", 0.80, 0.82, 0.85, n_test=100)
    assert c["recovery"]["value"] is None and c["recovery"]["status"] == "no_degradation"
    c = compare_metric("accuracy", "classification", 0.800, 0.799, 0.85, n_test=100)  # 0.001 < 1/100
    assert c["recovery"]["value"] is None and c["recovery"]["status"] == "below_noise"
    c = compare_metric("r2", "regression", 0.5, 0.3, 0.4, n_test=100)
    assert c["corrupted_pct_change"] is None   # % change of R^2 is not meaningful
