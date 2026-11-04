"""Spec 21.6-21.8: missing value, class imbalance and outlier corruption."""
import numpy as np
import pandas as pd
import pytest

from dq4ml.corruption import inject_imbalance, inject_missing, inject_outliers, resolve_severity
from dq4ml.errors import DQError


@pytest.fixture
def X(cls_df):
    return cls_df[["x1", "x2", "x3", "color"]].copy()


def test_missing_random_exact_count_and_original_unchanged(X):
    orig = X.copy()
    Xc, rep = inject_missing(X, ["x1", "x2", "color"], 0.10, "random", np.random.default_rng(0))
    assert X.equals(orig)                      # input untouched
    expected = round(0.10 * len(X) * 3)
    assert rep["cells_modified"] == expected == int(Xc.isna().sum().sum())
    assert Xc["x3"].isna().sum() == 0          # unselected column untouched
    assert abs(rep["actual_rate"] - 0.10) < 0.01
    assert rep["target_modified"] is False


def test_missing_columnwise_rate_per_column(X):
    Xc, rep = inject_missing(X, ["x1", "x2"], 0.2, "columnwise", np.random.default_rng(1))
    for c in ("x1", "x2"):
        assert Xc[c].isna().sum() == round(0.2 * len(X))


def test_missing_reproducible(X):
    a, _ = inject_missing(X, list(X.columns), 0.05, "random", np.random.default_rng(42))
    b, _ = inject_missing(X, list(X.columns), 0.05, "random", np.random.default_rng(42))
    c, _ = inject_missing(X, list(X.columns), 0.05, "random", np.random.default_rng(43))
    assert a.isna().equals(b.isna())
    assert not a.isna().equals(c.isna())


def test_imbalance_ratio_and_distribution(cls_df):
    X, y = cls_df[["x1", "x2"]], cls_df["label"]
    Xc, yc, rep = inject_imbalance(X, y, None, 5.0, np.random.default_rng(0))
    counts = yc.value_counts()
    minority = rep["minority_class"]
    assert counts.index[-1] == minority
    assert abs(counts.max() / counts[minority] - 5.0) < 0.5
    assert rep["distribution_before"] == {k: int(v) for k, v in y.value_counts().items()}
    assert len(Xc) == len(yc) == len(y) - rep["rows_removed"]
    # only rows of the minority class were removed
    other = [k for k in counts.index if k != minority][0]
    assert counts[other] == (y == other).sum()


def test_imbalance_unreachable_ratio_is_reported(cls_df):
    X, y = cls_df[["x1"]], cls_df["label"]
    ratio_now = y.value_counts().iloc[0] / y.value_counts().iloc[-1]
    with pytest.raises(DQError) as e:
        inject_imbalance(X, y, None, max(1.01, ratio_now * 0.9), np.random.default_rng(0))
    assert e.value.code == "ratio_not_reachable"
    with pytest.raises(DQError):
        inject_imbalance(X, y, "nope", 5, np.random.default_rng(0))


@pytest.mark.parametrize("method", ["extreme", "iqr"])
def test_outliers_injected_beyond_fences(X, method):
    Xc, rep = inject_outliers(X, ["x1", "x2"], 0.1, 4.0, method, np.random.default_rng(3))
    k = round(0.1 * len(X))
    assert rep["cells_modified"] == 2 * k
    for c in ("x1", "x2"):
        changed = (Xc[c] != X[c])
        assert changed.sum() == k
        q1, q3 = np.percentile(X[c], [25, 75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        assert ((Xc.loc[changed, c] < lo) | (Xc.loc[changed, c] > hi)).all()
    assert Xc["x3"].equals(X["x3"])


def test_severity_presets():
    assert resolve_severity("missing", "low") == 0.05
    assert resolve_severity("missing", "medium") == 0.10
    assert resolve_severity("missing", "high") == 0.20
    assert resolve_severity("imbalance", "high") == 10.0
    assert resolve_severity("missing", "custom", 15) == 0.15
    with pytest.raises(DQError):
        resolve_severity("missing", "custom", 95)
