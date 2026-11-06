"""Example plugin. Use it with:  dq4ml check data.csv --target label --plugin docs/examples/my_checks.py"""
import numpy as np

from dq4ml.quality import Issue, check


@check("age_in_range", dimension="validity", description="Ages must be between 0 and 120")
def age_in_range(ctx):
    """Domain rule: flags impossible ages. Does nothing if the table has no 'age' column."""
    if "age" not in ctx.df.columns:
        return []
    age = ctx.df["age"]
    bad = ((age < 0) | (age > 120)).to_numpy()
    if not bad.any():
        return []
    return [Issue("age_in_range", "validity", "error", f"{int(bad.sum())} ages outside 0-120",
                  column="age", count=int(bad.sum()), fraction=float(bad.mean()),
                  penalty=min(1.0, 5 * float(bad.mean())), rows=list(np.flatnonzero(bad)))]
