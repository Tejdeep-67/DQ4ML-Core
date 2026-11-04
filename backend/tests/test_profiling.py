"""Spec 21.2-21.5: profiling, missing value / imbalance / outlier detection."""
import numpy as np
import pandas as pd

from dq4ml.profiling import profile_dataset
from dq4ml.schema import infer_schema


def test_profile_overview_and_missing(cls_df):
    df = cls_df.copy()
    df.loc[[0, 1, 2], "x1"] = np.nan
    df.loc[[5], "color"] = None
    df = pd.concat([df, df.iloc[[10, 11]]], ignore_index=True)  # 2 duplicates
    prof = profile_dataset(df, infer_schema(df), "label")
    ov = prof["overview"]
    assert ov["rows"] == len(df)
    assert ov["missing_cells"] == 4
    assert ov["duplicate_rows"] == 2
    miss = {m["name"]: m["missing"] for m in prof["missing"]}
    assert miss["x1"] == 3 and miss["color"] == 1
    num = {p["name"]: p for p in prof["numeric"]}
    x2 = df["x2"].dropna()
    assert abs(num["x2"]["mean"] - x2.mean()) < 1e-9
    assert abs(num["x2"]["median"] - x2.median()) < 1e-9
    assert abs(num["x2"]["q1"] - x2.quantile(0.25)) < 1e-9
    assert sum(b["count"] for b in num["x2"]["histogram"]) == len(x2)
    cat = {p["name"]: p for p in prof["categorical"]}
    assert cat["color"]["unique"] == 3


def test_class_imbalance_detection(cls_df):
    prof = profile_dataset(cls_df, infer_schema(cls_df), "label", "classification")
    bal = prof["target"]["balance"]
    counts = cls_df["label"].value_counts()
    assert bal["majority_class"] == counts.index[0]
    assert bal["minority_class"] == counts.index[-1]
    assert abs(bal["imbalance_ratio"] - counts.iloc[0] / counts.iloc[-1]) < 1e-3
    assert any(f["issue"] == "imbalance" for f in prof["quality_flags"])


def test_iqr_outlier_detection():
    x = np.concatenate([np.linspace(10, 20, 98), [100.0, -50.0]])
    df = pd.DataFrame({"x": x, "y": ["a", "b"] * 50})
    prof = profile_dataset(df, infer_schema(df), "y")
    o = prof["numeric"][0]["outliers"]
    q1, q3 = np.percentile(x, [25, 75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    assert o["count"] == int(((x < lo) | (x > hi)).sum()) == 2
    assert "not proof of an error" in " ".join(prof["notes"])


def test_high_missingness_flag():
    df = pd.DataFrame({"a": [1.0] * 10 + [np.nan] * 30, "b": range(40), "t": ["x", "y"] * 20})
    prof = profile_dataset(df, infer_schema(df), "t")
    assert any("Over 60% missing" in f["text"] for f in prof["quality_flags"])
