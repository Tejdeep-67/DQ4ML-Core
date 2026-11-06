"""Core types of the data quality layer: issues, the check base class, the registry,
and the plugin loader.

A *check* looks at a table (and optionally a target column and a reference table) and
returns a list of :class:`Issue` objects. Checks are small classes registered with the
:func:`check` decorator, so a user plugin is a single decorated function or class.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

SEVERITIES = ("info", "warning", "error")
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITIES)}

# The quality dimensions every issue is filed under. The score is computed per dimension.
DIMENSIONS = (
    "completeness",   # missing and disguised-missing values
    "uniqueness",     # duplicate and conflicting rows
    "validity",       # types, formats, outliers, constant / id-like / redundant columns
    "balance",        # class balance and sample size
    "label_quality",  # suspected label errors
    "leakage",        # target leakage and train/test row overlap
    "drift",          # train / test shift (needs a reference table)
    "custom",         # plugins that do not pick a dimension
)


class DQ4MLError(Exception):
    """Raised for user errors (bad column name, unreadable plugin, failed quality gate)."""


@dataclass
class Issue:
    """One finding of one check.

    ``penalty`` (0..1) is how much of its dimension this finding costs; the scorer sums the
    penalties of a dimension and caps the total at 1 (see :mod:`dq4ml.quality.scoring`).
    ``rows`` are positional row indices (0-based, at most ``MAX_ROWS`` of them) that the
    finding points at; ``count`` is the true number of affected rows or cells.
    """

    check: str
    dimension: str
    severity: str
    message: str
    column: str | None = None
    count: int | None = None
    fraction: float | None = None
    penalty: float = 0.0
    rows: list[int] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    MAX_ROWS = 200

    def __post_init__(self):
        if self.severity not in SEVERITIES:
            raise DQ4MLError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")
        if self.dimension not in DIMENSIONS:
            raise DQ4MLError(f"dimension must be one of {DIMENSIONS}, got {self.dimension!r}")
        self.penalty = float(min(1.0, max(0.0, self.penalty)))
        self.rows = [int(r) for r in list(self.rows)[: self.MAX_ROWS]]

    def to_dict(self) -> dict:
        from ..utils import jsonsafe

        d = {
            "check": self.check,
            "dimension": self.dimension,
            "severity": self.severity,
            "message": self.message,
            "column": self.column,
            "count": self.count,
            "fraction": None if self.fraction is None else round(float(self.fraction), 6),
            "penalty": round(self.penalty, 6),
            "rows": self.rows,
            "details": self.details,
        }
        return jsonsafe(d)


@dataclass
class Context:
    """Everything a check may look at. ``df`` holds the *features and target together*."""

    df: pd.DataFrame
    target: str | None = None
    task: str | None = None              # "classification" | "regression" | None
    reference: pd.DataFrame | None = None  # earlier / training data to compare ``df`` against
    params: dict[str, dict] = field(default_factory=dict)  # per-check parameter overrides
    seed: int = 0
    fast: bool = False  # skip the slow model-based parts (adversarial validation, label and leakage models)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def features(self) -> list[str]:
        return [c for c in self.df.columns if c != self.target]

    @property
    def y(self) -> pd.Series | None:
        return self.df[self.target] if self.target else None

    def param(self, check_name: str, key: str, default):
        return self.params.get(check_name, {}).get(key, default)

    def numeric_columns(self, include_target: bool = False) -> list[str]:
        cols = [c for c in self.df.columns if include_target or c != self.target]
        return [c for c in cols if pd.api.types.is_numeric_dtype(self.df[c]) and not pd.api.types.is_bool_dtype(self.df[c])]

    def categorical_columns(self, include_target: bool = False) -> list[str]:
        cols = [c for c in self.df.columns if include_target or c != self.target]
        return [c for c in cols if c not in set(self.numeric_columns(include_target))]

    def cached(self, key: str, fn: Callable[[], Any]):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]


class Check:
    """Base class for checks. Subclass it, set ``name``/``dimension``, implement ``run``.

    ``needs_target`` / ``needs_reference`` make the runner skip the check (and say so in the
    report) when the input is missing.
    """

    name: str = ""
    dimension: str = "custom"
    description: str = ""
    needs_target: bool = False
    needs_reference: bool = False
    #: Cost class, used to let ``--fast`` skip the model-based checks.
    expensive: bool = False

    def run(self, ctx: Context) -> list[Issue]:  # pragma: no cover - interface
        raise NotImplementedError


class _FunctionCheck(Check):
    def __init__(self, fn, name, dimension, description, needs_target, needs_reference, expensive):
        self.fn = fn
        self.name = name
        self.dimension = dimension
        self.description = description
        self.needs_target = needs_target
        self.needs_reference = needs_reference
        self.expensive = expensive

    def run(self, ctx: Context) -> list[Issue]:
        out = self.fn(ctx)
        if out is None:
            return []
        if isinstance(out, Issue):
            return [out]
        return list(out)


REGISTRY: dict[str, Check] = {}
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")


def register(instance: Check, *, replace: bool = False) -> Check:
    """Add a check instance to the registry (what :func:`check` does for you)."""
    if not _NAME_RE.match(instance.name or ""):
        raise DQ4MLError(f"check name {instance.name!r} must match {_NAME_RE.pattern}")
    if instance.dimension not in DIMENSIONS:
        raise DQ4MLError(f"check {instance.name!r}: unknown dimension {instance.dimension!r}")
    if instance.name in REGISTRY and not replace:
        raise DQ4MLError(f"a check named {instance.name!r} is already registered (pass replace=True to override)")
    REGISTRY[instance.name] = instance
    return instance


def unregister(name: str) -> None:
    REGISTRY.pop(name, None)


def check(name: str | None = None, *, dimension: str = "custom", description: str = "",
          needs_target: bool = False, needs_reference: bool = False, expensive: bool = False,
          replace: bool = False):
    """Register a check. Works on a function ``f(ctx) -> Issue | list[Issue] | None`` or on a
    :class:`Check` subclass::

        @check("negative_prices", dimension="validity", description="prices must be >= 0")
        def negative_prices(ctx):
            bad = ctx.df["price"] < 0
            if bad.any():
                return Issue("negative_prices", "validity", "error", "negative prices",
                             column="price", count=int(bad.sum()), fraction=bad.mean(), penalty=0.3,
                             rows=list(np.flatnonzero(bad)))
    """

    def deco(obj):
        if inspect.isclass(obj) and issubclass(obj, Check):
            inst = obj()
            if name:
                inst.name = name
            register(inst, replace=replace)
            return obj
        doc = (inspect.getdoc(obj) or "").split("\n")[0]
        inst = _FunctionCheck(obj, name or obj.__name__, dimension, description or doc,
                              needs_target, needs_reference, expensive)
        register(inst, replace=replace)
        return obj

    return deco


def available_checks() -> list[Check]:
    _ensure_builtin()
    return [REGISTRY[k] for k in sorted(REGISTRY)]


_BUILTIN_LOADED = False
_LOADED_PLUGIN_FILES: set[str] = set()


def _ensure_builtin() -> None:
    global _BUILTIN_LOADED
    if not _BUILTIN_LOADED:
        _BUILTIN_LOADED = True
        from . import checks  # noqa: F401  (registers on import)
        load_entry_point_plugins()


def load_entry_point_plugins() -> list[str]:
    """Import every package that exposes the ``dq4ml.checks`` entry point group. The entry
    point value is a module (or ``module:callable``); importing it registers its checks."""
    loaded: list[str] = []
    try:
        from importlib.metadata import entry_points

        eps = entry_points(group="dq4ml.checks")
    except Exception:  # pragma: no cover - very old/odd environments
        return loaded
    for ep in eps:
        try:
            obj = ep.load()
            if callable(obj) and not inspect.isclass(obj):
                obj()
            loaded.append(ep.name)
        except Exception as exc:  # a broken third-party plugin must not break the tool
            import warnings

            warnings.warn(f"dq4ml plugin {ep.name!r} failed to load: {exc}", RuntimeWarning, stacklevel=2)
    return loaded


def load_plugin(spec: str) -> list[str]:
    """Load a plugin given as a ``.py`` file path or a dotted module name. Returns the names
    of the checks it registered."""
    _ensure_builtin()
    before = set(REGISTRY)
    p = Path(spec)
    if spec.endswith(".py") or p.exists():
        if not p.exists():
            raise DQ4MLError(f"plugin file not found: {spec}")
        key = str(p.resolve())
        if key in _LOADED_PLUGIN_FILES:
            return []  # loading the same file twice must not re-register its checks
        _LOADED_PLUGIN_FILES.add(key)
        modname = "dq4ml_plugin_" + re.sub(r"\W", "_", p.stem)
        s = importlib.util.spec_from_file_location(modname, p)
        if s is None or s.loader is None:
            raise DQ4MLError(f"cannot import plugin {spec}")
        mod = importlib.util.module_from_spec(s)
        sys.modules[modname] = mod
        try:
            s.loader.exec_module(mod)
        except DQ4MLError:
            raise
        except Exception as exc:
            raise DQ4MLError(f"plugin {spec} raised {type(exc).__name__}: {exc}") from exc
    else:
        try:
            importlib.import_module(spec)
        except Exception as exc:
            raise DQ4MLError(f"cannot import plugin module {spec!r}: {exc}") from exc
    return sorted(set(REGISTRY) - before)


def rows_of(mask) -> list[int]:
    """Positional indices where a boolean mask is true."""
    return [int(i) for i in np.flatnonzero(np.asarray(mask))]
