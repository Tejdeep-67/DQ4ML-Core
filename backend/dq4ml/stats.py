"""Statistical tests used by the analysis module.

* McNemar's test - paired correct/incorrect predictions of two classifiers on
  the same test rows (exact binomial version when discordant pairs < 25).
* Wilcoxon signed-rank - paired per-row absolute errors (regression) or paired
  per-run scores across repeated experiments.
* Paired t-test - reported next to Wilcoxon for repeated runs, with a
  Shapiro-Wilk check of the normality assumption.
* Holm-Bonferroni correction for families of comparisons.
"""
import math

import numpy as np
from scipy import stats

ALPHA = 0.05


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (None entries are skipped)."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    m = len(idx)
    adj = [None] * len(pvalues)
    order = sorted(idx, key=lambda i: pvalues[i])
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvalues[i])
        running = max(running, val)
        adj[i] = running
    return adj


def mcnemar(y_true, pred_a, pred_b, name_a="A", name_b="B"):
    y = np.asarray(y_true).astype(str)
    a = np.asarray(pred_a).astype(str) == y
    b_ = np.asarray(pred_b).astype(str) == y
    n01 = int(np.sum(a & ~b_))   # A right, B wrong
    n10 = int(np.sum(~a & b_))   # A wrong, B right
    n = int(len(y))
    disc = n01 + n10
    res = {
        "test": "McNemar",
        "comparison": f"{name_a} vs {name_b}",
        "n_test_rows": n,
        "both_correct": int(np.sum(a & b_)),
        "both_wrong": int(np.sum(~a & ~b_)),
        f"only_{name_a.lower()}_correct": n01,
        f"only_{name_b.lower()}_correct": n10,
        "discordant_pairs": disc,
        "null_hypothesis": f"{name_a} and {name_b} have the same error rate on these test rows (discordant pairs are equally likely in both directions).",
    }
    if disc == 0:
        res.update({"variant": None, "statistic": None, "p_value": None, "applicable": False,
                    "interpretation": "The two models were right and wrong on exactly the same test rows, so there is no evidence of any difference (the test needs at least one discordant pair)."})
        return res
    if disc < 25:
        p = min(1.0, 2.0 * stats.binom.cdf(min(n01, n10), disc, 0.5))
        res.update({"variant": "exact binomial (fewer than 25 discordant pairs)", "statistic": float(min(n01, n10)), "p_value": float(p)})
    else:
        chi2 = (abs(n01 - n10) - 1.0) ** 2 / disc
        res.update({"variant": "chi-square with continuity correction", "statistic": float(chi2), "p_value": float(stats.chi2.sf(chi2, 1))})
    res["applicable"] = True
    return res


def wilcoxon_paired(x, y, name_x, name_y, unit):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    d = x - y
    n = int(len(d))
    nz = int(np.sum(d != 0))
    res = {"test": "Wilcoxon signed-rank", "comparison": f"{name_x} vs {name_y}", "n_pairs": n,
           "nonzero_differences": nz, "unit": unit,
           "median_difference": float(np.median(d)) if n else None,
           "null_hypothesis": f"The paired differences between {name_x} and {name_y} are symmetric around zero."}
    if nz == 0:
        res.update({"applicable": False, "statistic": None, "p_value": None,
                    "interpretation": "All paired differences are exactly zero; there is nothing to test."})
        return res
    min_p = 2.0 / (2 ** nz)
    if min_p > ALPHA:
        res.update({"applicable": False, "statistic": None, "p_value": None, "minimum_possible_p": min_p,
                    "interpretation": f"Only {nz} non-zero paired difference(s). With so few pairs the smallest possible two-sided p-value is {min_p:.4f}, "
                                      f"which can never reach {ALPHA}. Run more repetitions (at least 6) before testing."})
        return res
    r = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    res.update({"applicable": True, "statistic": float(r.statistic), "p_value": float(r.pvalue),
                "method": "exact" if nz <= 50 else "normal approximation"})
    return res


def paired_t(x, y, name_x, name_y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    d = x - y
    n = int(len(d))
    res = {"test": "Paired t-test", "comparison": f"{name_x} vs {name_y}", "n_pairs": n,
           "mean_difference": float(d.mean()) if n else None,
           "assumption": "Differences are approximately normally distributed."}
    if n < 3:
        res.update({"applicable": False, "p_value": None, "statistic": None,
                    "interpretation": "A paired t-test needs at least 3 paired runs."})
        return res
    if np.allclose(d, d[0]):
        res.update({"applicable": False, "p_value": None, "statistic": None,
                    "interpretation": "Every paired difference is identical, so the t statistic is undefined."})
        return res
    t = stats.ttest_rel(x, y)
    sh = stats.shapiro(d)
    res.update({"applicable": True, "statistic": float(t.statistic), "p_value": float(t.pvalue),
                "shapiro_p": float(sh.pvalue),
                "normality_ok": bool(sh.pvalue >= ALPHA),
                "note": None if sh.pvalue >= ALPHA else "Shapiro-Wilk rejects normality of the differences; prefer the Wilcoxon result."})
    if n < 6:
        res["note"] = ((res.get("note") or "") + " With fewer than 6 runs the normality check has very little power.").strip()
    return res


def interpret(res, alpha=ALPHA, adjusted_key="p_holm"):
    if not res.get("applicable"):
        return res
    p = res.get(adjusted_key, res.get("p_value"))
    if p is None:
        return res
    sig = p < alpha
    res["significant"] = bool(sig)
    which = "Holm-adjusted p" if adjusted_key in res else "p"
    if sig:
        res["interpretation"] = f"{which} = {p:.4g} < {alpha}: the null hypothesis is rejected for these test conditions. This is evidence of a difference here, not proof it generalises to other datasets or seeds."
    else:
        res["interpretation"] = f"{which} = {p:.4g} \u2265 {alpha}: no statistically significant difference was detected. This does not prove the conditions are equivalent."
    return res


def adjust_family(results):
    adj = holm([r.get("p_value") if r.get("applicable") else None for r in results])
    for r, a in zip(results, adj):
        if a is not None:
            r["p_holm"] = a
        interpret(r)
    return results
