# Writing a custom check

A check is a function that gets a `Context` and returns `Issue` objects. Register it with `@check`.

```python
# my_checks.py
import numpy as np
from dq4ml.quality import Issue, check

@check("age_in_range", dimension="validity", description="Ages must be between 0 and 120")
def age_in_range(ctx):
    if "age" not in ctx.df.columns:
        return []
    bad = ((ctx.df["age"] < 0) | (ctx.df["age"] > 120)).to_numpy()
    if not bad.any():
        return []
    return [Issue("age_in_range", "validity", "error", f"{bad.sum()} ages outside 0-120",
                  column="age", count=int(bad.sum()), fraction=float(bad.mean()),
                  penalty=min(1.0, 5 * float(bad.mean())), rows=list(np.flatnonzero(bad)))]
```

Use it from any entry point:

```bash
dq4ml check data.csv --plugin my_checks.py                # CLI
```
```python
from dq4ml.quality import analyze, load_plugin
load_plugin("my_checks.py"); analyze(df)                  # Python (or just import the module)
```
```yaml
- uses: Tejdeep-67/DQ4ML-Core@main                         # GitHub Action
  with: { file: data.csv, plugin: my_checks.py }
```

## The pieces

* `ctx.df` - the table (features and target together; row positions are 0-based), `ctx.target`, `ctx.task`, `ctx.reference`, `ctx.seed`, `ctx.fast`,
  `ctx.features`, `ctx.numeric_columns()`, `ctx.categorical_columns()`, `ctx.param(check_name, key, default)` (values from `[params.<check>]` in `dq4ml.toml`).
* `Issue(check, dimension, severity, message, column=None, count=None, fraction=None, penalty=0.0, rows=[], details={})` - `severity` is `info`, `warning` or `error`;
  `penalty` (0-1) is how much of the dimension's 100 points this finding costs; the dimension's penalties are summed and capped at 1.
* Dimensions: `completeness`, `uniqueness`, `validity`, `balance`, `label_quality`, `leakage`, `drift`, `custom`.
* `@check(name, dimension=..., needs_target=False, needs_reference=False, expensive=False)`. A check that needs a missing input is reported as *skipped* with the reason.
  `expensive=True` marks model-based checks, which `--fast` skips.
* A class works too: subclass `dq4ml.quality.Check`, implement `run(self, ctx)`, decorate it with `@check()`.
* A check that raises is recorded as `failed` in the report (with the exception text) and the other checks still run; `analyze(..., strict=True)` re-raises.

## Distributing a plugin as a package

Expose the module through the `dq4ml.checks` entry point group and it is loaded automatically wherever `dq4ml` runs:

```toml
[project.entry-points."dq4ml.checks"]
my_company_rules = "my_company.dq_rules"      # importing the module registers its checks
```
