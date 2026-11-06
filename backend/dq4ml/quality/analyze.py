"""Run the checks and assemble a report."""
from __future__ import annotations

import time
import warnings
from typing import Iterable

import numpy as np
import pandas as pd

from .. import __version__
from ..utils import utcnow_iso
from .core import Check, Context, DQ4MLError, Issue, REGISTRY, SEVERITY_RANK, _ensure_builtin, available_checks
from .helpers import infer_task, is_numeric_series
from .report import SCHEMA, Report
from .scoring import WEIGHTS, grade, overall_score, score_dimensions


def column_summary(df: pd.DataFrame, target: str | None, issue_counts: dict[str, int]) -> list[dict]:
    out = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        numeric = is_numeric_series(s)
        d = {"name": str(c), "dtype": str(s.dtype), "kind": "numeric" if numeric else "categorical",
             "role": "target" if c == target else "feature",
             "missing": int(s.isna().sum()), "missing_fraction": round(float(s.isna().mean()), 6) if n else 0.0,
             "unique": int(nn.astype(str).nunique()) if not numeric else int(nn.nunique()),
             "issues": issue_counts.get(str(c), 0)}
        if numeric and len(nn):
            x = nn.to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            if len(x):
                counts, edges = np.histogram(x, bins=min(20, max(1, len(np.unique(x)))))
                d.update({"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()), "median": float(np.median(x)),
                          "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                          "histogram": [{"x0": float(edges[i]), "x1": float(edges[i + 1]), "count": int(counts[i])} for i in range(len(counts))]})
        elif len(nn):
            vc = nn.astype(str).value_counts().head(8)
            d["top_values"] = [{"value": str(k), "count": int(v)} for k, v in vc.items()]
        out.append(d)
    return out


def analyze(df: pd.DataFrame, target: str | None = None, *, task: str | None = None,
            reference: pd.DataFrame | None = None, checks: Iterable[str] | None = None,
            skip: Iterable[str] = (), fast: bool = False, params: dict | None = None, seed: int = 0,
            name: str = "dataset", strict: bool = False, max_rows: int | None = None) -> Report:
    """Check a table and return a :class:`~dq4ml.quality.report.Report`.

    ``target`` enables the label, balance and leakage checks; ``reference`` (usually the
    training table) enables the drift checks. ``fast`` skips the model-based checks.
    ``checks`` selects checks by name (default: all registered); ``skip`` removes some.
    A check that raises is recorded as ``failed`` in the report (``strict=True`` re-raises).
    """
    _ensure_builtin()
    if not isinstance(df, pd.DataFrame):
        raise DQ4MLError("analyze() needs a pandas DataFrame")
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise DQ4MLError("the table is empty")
    if target is not None and target not in df.columns:
        raise DQ4MLError(f"target column {target!r} not found; columns are {list(df.columns)[:20]}")
    if df.columns.duplicated().any():
        raise DQ4MLError(f"duplicate column names: {sorted(set(df.columns[df.columns.duplicated()]))[:5]}")
    df = df.reset_index(drop=True)
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).sort_index().reset_index(drop=True)
    if reference is not None:
        reference = reference.reset_index(drop=True)
    t0 = time.perf_counter()
    task_resolved = (task or infer_task(df[target])) if target else None
    ctx = Context(df=df, target=target, task=task_resolved, reference=reference, params=params or {}, seed=seed, fast=fast)

    wanted = set(checks) if checks is not None else None
    if wanted is not None:
        unknown = wanted - set(REGISTRY)
        if unknown:
            raise DQ4MLError(f"unknown check(s) {sorted(unknown)}; available: {sorted(REGISTRY)}")
    skip = set(skip)
    issues: list[Issue] = []
    ran: list[dict] = []
    evaluated: set[str] = set()
    for chk in available_checks():
        if (wanted is not None and chk.name not in wanted) or chk.name in skip:
            ran.append({"name": chk.name, "dimension": chk.dimension, "status": "skipped", "reason": "not selected", "seconds": 0.0, "issues": 0})
            continue
        reason = None
        if chk.needs_target and not target:
            reason = "needs a target column"
        elif chk.needs_reference and reference is None:
            reason = "needs a reference table"
        elif fast and chk.expensive:
            reason = "model-based check skipped by fast mode"
        if reason:
            ran.append({"name": chk.name, "dimension": chk.dimension, "status": "skipped", "reason": reason, "seconds": 0.0, "issues": 0})
            continue
        t1 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                found = chk.run(ctx) or []
            found = [f for f in found if isinstance(f, Issue)]
            for f in found:
                f.check = f.check or chk.name
            issues.extend(found)
            evaluated.add(chk.dimension)
            evaluated.update(f.dimension for f in found)
            ran.append({"name": chk.name, "dimension": chk.dimension, "status": "ran", "reason": None,
                        "seconds": round(time.perf_counter() - t1, 4), "issues": len(found)})
        except Exception as exc:
            if strict:
                raise
            ran.append({"name": chk.name, "dimension": chk.dimension, "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}", "seconds": round(time.perf_counter() - t1, 4), "issues": 0})
    issues.sort(key=lambda i: (-SEVERITY_RANK[i.severity], -i.penalty, i.check, i.column or ""))
    issue_dicts = [i.to_dict() for i in issues]
    counts: dict[str, int] = {}
    for i in issues:
        if i.column and i.severity != "info":
            for part in str(i.column).split(" | "):
                counts[part] = counts.get(part, 0) + 1
    dims = score_dimensions(issues, evaluated)
    overall = overall_score(dims)
    data = {
        "schema": SCHEMA,
        "tool": {"name": "dq4ml", "version": __version__},
        "created_at": utcnow_iso(),
        "dataset": {"name": name, "rows": int(len(df)), "columns": int(df.shape[1]), "target": target, "task": task_resolved,
                    "reference_rows": None if reference is None else int(len(reference)), "seed": seed},
        "score": {"overall": overall, "grade": grade(overall), "dimensions": dims, "weights": WEIGHTS},
        "checks": ran,
        "issues": issue_dicts,
        "columns": column_summary(df, target, counts),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    return Report(data)
