"""dq4ml.quality - automatic data quality checks for tabular machine learning.

from dq4ml.quality import analyze
report = analyze(df, target="label")
report.score, report.grade
report.save("report.html")

Everything here depends only on numpy, pandas, scipy and scikit-learn.
"""
from .analyze import analyze
from .core import Check, Context, DQ4MLError, Issue, available_checks, check, load_plugin, register, unregister
from .report import Report, compare_reports, render_dashboard_html
from .scoring import WEIGHTS
from . import pandas_ext  # noqa: F401  (registers the DataFrame.dq accessor)

__all__ = ["analyze", "Check", "Context", "DQ4MLError", "Issue", "Report", "available_checks", "check",
           "compare_reports", "load_plugin", "register", "render_dashboard_html", "unregister", "WEIGHTS"]
