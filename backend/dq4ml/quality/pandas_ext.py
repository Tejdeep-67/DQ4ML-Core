"""``df.dq`` - a pandas accessor.

    import dq4ml.quality.pandas_ext          # registers the accessor (also done by `import dq4ml.quality.pandas_ext`)
    df.dq.check(target="label").score
    df.dq.report("report.html", target="label")
    df.dq.drift(train_df)
"""
from __future__ import annotations

import pandas as pd

from .analyze import analyze
from .report import Report


@pd.api.extensions.register_dataframe_accessor("dq")
class DataQualityAccessor:
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def check(self, target: str | None = None, **kw) -> Report:
        """Run all applicable checks; keyword arguments go to :func:`analyze`."""
        return analyze(self._df, target, **kw)

    def score(self, target: str | None = None, **kw) -> float | None:
        return self.check(target, **kw).score

    def report(self, path, target: str | None = None, **kw) -> Report:
        """Run the checks and write the report (``.html``, ``.md`` or ``.json`` by extension)."""
        rep = self.check(target, **kw)
        rep.save(path)
        return rep

    def drift(self, reference: pd.DataFrame, **kw) -> Report:
        """Compare this table with ``reference`` (only the drift checks)."""
        return analyze(self._df, None, reference=reference, checks=["drift"], **kw)
