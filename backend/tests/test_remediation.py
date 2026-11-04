"""Spec 21.9-21.11: missing value, class imbalance and outlier remediation."""
import numpy as np
import pandas as pd
import pytest

from dq4ml.corruption import inject_imbalance, inject_missing, inject_outliers
from dq4ml.errors import DQError
from dq4ml.remediation import remediate_imbalance, remediate_missing, remediate_outliers

NUM, CAT = ["x1", "x2", "x3"], ["color"]


@pytest.fixture
def corrupted(cls_df):
    X = cls_df[NUM + CAT].copy()
    Xc, _ = inject_missing(X, NUM + CAT, 0.1, "random", np.random.default_rng(0))
    return X, Xc, cls_df["label"]


@pytest.mark.parametrize("method", ["mean", "median", "mode", "knn"])
def test_imputation_fills_every_cell(corrupted, method):
    X, Xc, y = corrupted
    Xr, yr, rep = remediate_missing(Xc, y, method, {}, NUM, CAT, "classification")
    assert Xr.isna().sum().sum() == 0
    assert len(Xr) == len(Xc)
    assert rep["cells_imputed"] == Xc.isna().sum().sum()
    assert set(Xr["color"]) <= {"red", "green", "blue"}
    # observed values are never changed
    obs = Xc["x1"].notna()
    assert np.allclose(Xr.loc[obs, "x1"], Xc.loc[obs, "x1"])


def test_mean_and_median_use_training_statistics(corrupted):
    _, Xc, y = corrupted
    Xr, _, _ = remediate_missing(Xc, y, "mean", {}, NUM, CAT, "classification")
    miss = Xc["x2"].isna()
    assert np.allclose(Xr.loc[miss, "x2"], Xc["x2"].mean())
    Xr, _, _ = remediate_missing(Xc, y, "median", {}, NUM, CAT, "classification")
    assert np.allclose(Xr.loc[miss, "x2"], Xc["x2"].median())


def test_row_deletion_and_guard(cls_df):
    X = cls_df[NUM + CAT]
    Xc, _ = inject_missing(X, ["x1"], 0.1, "columnwise", np.random.default_rng(0))
    Xr, yr, rep = remediate_missing(Xc, cls_df["label"], "drop_rows", {}, NUM, CAT, "classification")
    assert len(Xr) == len(X) - round(0.1 * len(X)) == len(yr)
    assert rep["rows_removed"] == round(0.1 * len(X))
    Xc2, _ = inject_missing(X, NUM + CAT, 0.3, "random", np.random.default_rng(0))
    with pytest.raises(DQError) as e:
        remediate_missing(Xc2, cls_df["label"], "drop_rows", {}, NUM, CAT, "classification")
    assert e.value.code == "too_much_deletion"


def test_column_deletion(cls_df):
    X = cls_df[NUM + CAT]
    Xc, _ = inject_missing(X, ["x3"], 0.3, "columnwise", np.random.default_rng(0))
    Xr, _, rep = remediate_missing(Xc, cls_df["label"], "drop_columns", {"column_threshold": 0.1}, NUM, CAT, "classification")
    assert "x3" not in Xr.columns and rep["columns_removed"] == ["x3"]
    assert len(Xr) == len(X)


@pytest.mark.parametrize("method", ["random_oversample", "random_undersample", "smote"])
def test_imbalance_remediation_balances_classes(cls_df, method):
    X, y = cls_df[NUM + CAT], cls_df["label"]
    Xc, yc, _ = inject_imbalance(X, y, None, 5.0, np.random.default_rng(0))
    Xr, yr, rep = remediate_imbalance(Xc, yc, method, {}, NUM, CAT, seed=0)
    counts = yr.value_counts()
    assert counts.iloc[0] == counts.iloc[-1]
    assert list(Xr.columns) == NUM + CAT
    assert Xr.isna().sum().sum() == 0
    if method == "smote":
        assert rep["variant"] == "SMOTE-NC"          # categorical feature present
        assert set(Xr["color"]) <= {"red", "green", "blue"}


def test_smote_reduces_k_for_tiny_class(cls_df):
    X, y = cls_df[NUM], cls_df["label"]
    minority = y.value_counts().index[-1]
    keep = np.r_[np.flatnonzero(y != minority), np.flatnonzero(y == minority)[:3]]
    Xs, ys = X.iloc[keep].reset_index(drop=True), y.iloc[keep].reset_index(drop=True)
    Xr, yr, rep = remediate_imbalance(Xs, ys, "smote", {"k": 5}, NUM, [], seed=0)
    assert rep["k_neighbors_used"] == 2 and "reduced" in rep["note"]
    keep1 = np.r_[np.flatnonzero(y != minority), np.flatnonzero(y == minority)[:1]]
    with pytest.raises(DQError):
        remediate_imbalance(X.iloc[keep1].reset_index(drop=True), y.iloc[keep1].reset_index(drop=True), "smote", {}, NUM, [], seed=0)


def test_outlier_remediation(cls_df):
    X, y = cls_df[NUM + CAT], cls_df["label"]
    Xc, _ = inject_outliers(X, ["x1"], 0.05, 6.0, "extreme", np.random.default_rng(0))
    q1, q3 = np.percentile(Xc["x1"], [25, 75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    out = (Xc["x1"] < lo) | (Xc["x1"] > hi)
    Xr, _, rep = remediate_outliers(Xc, y, "iqr_cap", {}, ["x1"], "classification")
    assert Xr["x1"].between(lo, hi).all() and rep["values_changed"] == out.sum()
    assert Xr["x2"].equals(Xc["x2"])        # unselected columns untouched
    Xr, _, _ = remediate_outliers(Xc, y, "median_replace", {}, ["x1"], "classification")
    assert np.allclose(Xr.loc[out, "x1"], Xc["x1"].median())
    Xr, yr, rep = remediate_outliers(Xc, y, "iqr_remove", {}, ["x1"], "classification")
    assert len(Xr) == len(Xc) - out.sum() == len(yr) and rep["rows_removed"] == out.sum()


def test_outlier_removal_guard(cls_df):
    X, y = cls_df[NUM], cls_df["label"]
    Xc, _ = inject_outliers(X, NUM, 0.2, 6.0, "extreme", np.random.default_rng(0))
    with pytest.raises(DQError) as e:
        remediate_outliers(Xc, y, "iqr_remove", {}, NUM, "classification")
    assert e.value.code == "too_much_deletion"
