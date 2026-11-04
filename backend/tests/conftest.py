import io

import numpy as np
import pandas as pd
import pytest

from dq4ml.service import Service
from dq4ml.store import Store


def make_classification_df(n=400, seed=0, imbalance=0.35):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(5, 2, n)
    x3 = rng.uniform(0, 10, n)
    color = rng.choice(["red", "green", "blue"], n)
    logit = 1.5 * x1 - 0.6 * (x2 - 5) + 0.3 * (color == "red") - 1.0 + np.log(imbalance / (1 - imbalance)) + 0.5
    y = np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-logit)), "yes", "no")
    return pd.DataFrame({"row_id": np.arange(1, n + 1), "x1": x1, "x2": x2, "x3": x3, "color": color,
                         "const": 1, "label": y})


def make_regression_df(n=300, seed=1):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, n)
    b = rng.normal(0, 1, n)
    c = rng.choice(["u", "v"], n)
    y = 3 * a - 2 * b + (c == "u") * 1.5 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"a": a, "b": b, "c": c, "y": y})


def to_csv_bytes(df, sep=",", encoding="utf-8"):
    buf = io.StringIO()
    df.to_csv(buf, index=False, sep=sep)
    return buf.getvalue().encode(encoding)


@pytest.fixture
def cls_df():
    return make_classification_df()


@pytest.fixture
def reg_df():
    return make_regression_df()


@pytest.fixture
def service(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'test.sqlite'}", str(tmp_path / "data"))
    return Service(store, engine_name="test")


@pytest.fixture
def cls_dataset(service, cls_df):
    ds = service.upload("ws", "cls.csv", to_csv_bytes(cls_df))
    return service.update_schema("ws", ds["id"], {}, "label", "classification")


@pytest.fixture
def reg_dataset(service, reg_df):
    ds = service.upload("ws", "reg.csv", to_csv_bytes(reg_df))
    return service.update_schema("ws", ds["id"], {}, "y", "regression")


def base_cfg(ds_id, **kw):
    cfg = {"dataset_id": ds_id, "target": "label", "issue": "missing", "corruption": {"severity": "medium"},
           "remediation": {"method": "median"}, "model": {"name": "logistic_regression"},
           "split": {"test_size": 0.25, "seed": 7}, "explain": {"enabled": False}}
    cfg.update(kw)
    return cfg
