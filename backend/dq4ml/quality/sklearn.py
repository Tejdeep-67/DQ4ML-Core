"""scikit-learn integration: a transformer that gates a pipeline on data quality.

    from sklearn.pipeline import make_pipeline
    from dq4ml.quality.sklearn import DataQualityGate

    pipe = make_pipeline(DataQualityGate(fail_under=70, on_fail="raise"), preprocessing, model)
    pipe.fit(X_train, y_train)          # raises DataQualityError if the training data is bad
    pipe.predict(X_new)                 # warns if X_new drifted away from X_train

The gate never changes the data: ``transform`` returns its input untouched (so it is safe in a
pipeline and in cross-validation), it only inspects, warns or raises.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .analyze import analyze
from .core import DQ4MLError
from .report import Report


class DataQualityError(DQ4MLError):
    """Raised by :class:`DataQualityGate` when the data fails the gate."""

    def __init__(self, message: str, report: Report):
        super().__init__(message)
        self.report = report


class DataQualityWarning(UserWarning):
    pass


class DataQualityGate(BaseEstimator, TransformerMixin):
    """Check the training data when fitted and, optionally, every batch that is transformed.

    Parameters
    ----------
    fail_under : float or None
        Minimum overall score (0-100) the training data must reach.
    fail_on : {"error", "warning", None}
        Fail when any issue of this severity (or worse) exists.
    on_fail : {"raise", "warn", "ignore"}
        What to do when the gate fails.
    check_drift : bool
        Compare each transformed batch with the training data (needs ``fit`` data kept in memory
        up to ``reference_rows`` rows) and warn on drift. ``drift_threshold`` is the lowest
        drift-dimension score that is accepted.
    checks, skip, fast, params, seed
        Passed to :func:`dq4ml.quality.analyze`. ``fast=True`` leaves out model-based checks.
    """

    def __init__(self, fail_under=None, fail_on=None, on_fail="raise", check_drift=True, drift_threshold=70.0,
                 reference_rows=5000, checks=None, skip=(), fast=False, params=None, seed=0, task=None):
        self.fail_under = fail_under
        self.fail_on = fail_on
        self.on_fail = on_fail
        self.check_drift = check_drift
        self.drift_threshold = drift_threshold
        self.reference_rows = reference_rows
        self.checks = checks
        self.skip = skip
        self.fast = fast
        self.params = params
        self.seed = seed
        self.task = task

    # -- helpers --------------------------------------------------------------------
    def _frame(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            arr = np.asarray(X)
            if arr.ndim != 2:
                raise ValueError("DataQualityGate expects a 2-D X")
            names = list(getattr(self, "feature_names_in_", [f"x{i}" for i in range(arr.shape[1])]))
            df = pd.DataFrame(arr, columns=names)
        df.columns = [str(c) for c in df.columns]
        target = None
        if y is not None:
            target = "__target__"
            df[target] = np.asarray(y).reshape(len(df), -1)[:, 0] if np.ndim(y) > 1 else np.asarray(y)
        return df, target

    def _handle(self, report: Report, what: str):
        why = report.failures(fail_under=self.fail_under, fail_on=self.fail_on)
        if not why:
            return
        msg = f"data quality gate failed on {what}: " + "; ".join(why)
        if self.on_fail == "raise":
            raise DataQualityError(msg, report)
        if self.on_fail == "warn":
            warnings.warn(msg, DataQualityWarning, stacklevel=3)

    # -- estimator API --------------------------------------------------------------
    def fit(self, X, y=None):
        if self.on_fail not in ("raise", "warn", "ignore"):
            raise ValueError("on_fail must be 'raise', 'warn' or 'ignore'")
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.array([str(c) for c in X.columns], dtype=object)
        else:
            n = np.asarray(X).shape[1]
            self.feature_names_in_ = np.array([f"x{i}" for i in range(n)], dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        df, target = self._frame(X, y)
        self.report_ = analyze(df, target, task=self.task, checks=self.checks, skip=self.skip, fast=self.fast,
                               params=self.params, seed=self.seed, name="training data")
        if self.check_drift:
            ref = df.drop(columns=[target]) if target else df
            if len(ref) > self.reference_rows:
                ref = ref.sample(self.reference_rows, random_state=self.seed)
            self.reference_ = ref.reset_index(drop=True)
        self._handle(self.report_, "the training data")
        return self

    def transform(self, X):
        if not hasattr(self, "report_"):
            raise DQ4MLError("DataQualityGate is not fitted")
        if self.check_drift and getattr(self, "reference_", None) is not None:
            df, _ = self._frame(X)
            if len(df) >= 50:
                rep = analyze(df, None, reference=self.reference_, checks=["drift"], seed=self.seed, name="new data", fast=self.fast)
                self.last_drift_report_ = rep
                dscore = rep.dimensions.get("drift")
                if dscore is not None and dscore < self.drift_threshold and self.on_fail != "ignore":
                    msg = f"data drift: drift score {dscore:.0f} < {self.drift_threshold:g} vs the training data"
                    if self.on_fail == "raise":
                        raise DataQualityError(msg, rep)
                    warnings.warn(msg, DataQualityWarning, stacklevel=2)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.string = True
        return tags
