"""Transparent scoring. No learned weights, no hidden constants: every number is in this file.

Each dimension starts at 100. Every :class:`~dq4ml.quality.core.Issue` carries a ``penalty`` in
[0, 1] chosen by its check (a saturating function of how much data it affects, documented in
the check). A dimension's score is ``100 * (1 - min(1, sum of penalties))``. The overall score
is the weighted mean of the dimensions that were actually evaluated (a dimension whose checks
did not run - for example ``label_quality`` without a target - is reported as ``null`` and is
left out of the mean rather than counted as perfect).

The score is a *triage signal*, not a measurement of model accuracy; see docs/BENCHMARK.md for
how well it tracks the real accuracy loss on public datasets.
"""
from __future__ import annotations

from .core import DIMENSIONS, Issue

WEIGHTS = {
    "completeness": 0.20,
    "uniqueness": 0.10,
    "validity": 0.20,
    "balance": 0.10,
    "label_quality": 0.20,
    "leakage": 0.10,
    "drift": 0.10,
    "custom": 0.10,
}


def score_dimensions(issues: list[Issue], evaluated: set[str]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for dim in DIMENSIONS:
        if dim not in evaluated:
            out[dim] = None
            continue
        total = sum(i.penalty for i in issues if i.dimension == dim)
        out[dim] = round(100.0 * (1.0 - min(1.0, total)), 2)
    return out


def overall_score(dim_scores: dict[str, float | None]) -> float | None:
    num = den = 0.0
    for dim, s in dim_scores.items():
        if s is None:
            continue
        num += WEIGHTS[dim] * s
        den += WEIGHTS[dim]
    return round(num / den, 2) if den else None


def grade(score: float | None) -> str:
    if score is None:
        return "n/a"
    for cutoff, letter in ((95, "A"), (85, "B"), (70, "C"), (50, "D")):
        if score >= cutoff:
            return letter
    return "F"
