import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def clean_df():
    """A clean, learnable binary classification table with known structure."""
    rng = np.random.default_rng(42)
    n = 1500
    a = rng.normal(0, 1, n)
    b = rng.normal(5, 2, n)
    c = rng.uniform(0, 10, n)
    color = rng.choice(["red", "green", "blue"], n)
    logit = 6.0 * (2.0 * a - 0.8 * (b - 5) + 0.5 * (color == "red"))
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"a": a, "b": b, "c": c, "color": color, "label": y})
