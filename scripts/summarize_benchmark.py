"""Turn documentation/results/benchmark.csv into tables (markdown) and figures (PNG).

    MPLBACKEND=Agg python scripts/summarize_benchmark.py documentation/results

Needs pandas and matplotlib. Reads only the CSV written by run_benchmark.py.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "documentation/results"
df = pd.read_csv(os.path.join(OUT, "benchmark.csv"))
meta = json.load(open(os.path.join(OUT, "benchmark-meta.json")))
refused = df[df["status"] == "refused"].copy()
failed = df[df["status"] == "failed"].copy()
df = df[df["status"] == "completed"].copy()
SEV = ["low", "medium", "high"]
LOWER = {"rmse", "mae", "mse"}
df["higher_better"] = ~df["metric"].isin(LOWER)
# A mean can be dominated by one unusual split (e.g. OLS extrapolating on an extreme test row).
# When mean and median disagree by more than 25% for any condition of a dataset+model, that whole
# group is summarised with medians instead and marked with a dagger.
for c in ("baseline", "corrupted", "remediated"):
    df[f"skew_{c}"] = (df[c] - df[f"{c}_median"]).abs() / df[f"{c}_median"].abs() > 0.25
df["skewed"] = df[["skew_baseline", "skew_corrupted", "skew_remediated"]].any(axis=1)
skewed_groups = set(df.loc[df["skewed"], ["dataset", "model"]].itertuples(index=False, name=None))
df["use_median"] = [(d, m) in skewed_groups for d, m in zip(df["dataset"], df["model"])]
for c in ("baseline", "corrupted", "remediated"):
    df[f"{c}_mean"] = df[c]
    df[c] = np.where(df["use_median"], df[f"{c}_median"], df[c])


def _recovery(r):
    if not r["use_median"]:
        return r["recovery_pct"]
    hb = r["metric"] not in LOWER
    loss = (r["baseline"] - r["corrupted"]) if hb else (r["corrupted"] - r["baseline"])
    if loss <= 0.005 * abs(r["baseline"]):
        return np.nan
    won = (r["remediated"] - r["corrupted"]) if hb else (r["corrupted"] - r["remediated"])
    return won / loss * 100


df["recovery_pct"] = df.apply(_recovery, axis=1)
sign = np.where(df["higher_better"], 1.0, -1.0)
# change relative to the baseline, in % of the baseline value; positive = better
df["cost_pct"] = sign * (df["corrupted"] - df["baseline"]) / df["baseline"].abs() * 100
df["gain_pct"] = sign * (df["remediated"] - df["corrupted"]) / df["baseline"].abs() * 100
df["gain_med_pct"] = sign * (df["remediated_median"] - df["corrupted_median"]) / df["baseline_median"].abs() * 100
df.loc[df["use_median"], "recovery_status"] = "from medians"
p = df["wilcoxon_p_holm_corr_vs_rem"]
df["sig_better"] = (p < 0.05) & (df["gain_pct"] > 0)
df["sig_worse"] = (p < 0.05) & (df["gain_pct"] < 0)
MODEL = {"logistic_regression": "LogReg", "random_forest": "RF", "linear_regression": "LinReg", "random_forest_regressor": "RF"}
df["model_s"] = df["model"].map(MODEL)
refused["model_s"] = refused["model"].map(MODEL)
df["model_s"] = df["model_s"] + np.where(df["use_median"], " †", "")
METHOD = {"mean": "Mean", "median": "Median", "mode": "Mode", "knn": "KNN", "drop_rows": "Drop rows", "drop_columns": "Drop columns",
          "random_oversample": "Oversample", "random_undersample": "Undersample", "smote": "SMOTE",
          "iqr_remove": "IQR remove", "iqr_cap": "IQR cap", "median_replace": "Median repl."}
df["method_s"] = df["method"].map(lambda m: METHOD.get(m, m))
ISSUES = ["missing", "imbalance", "outliers"]
df["_i"] = df["issue"].map(ISSUES.index)
df["_s"] = df["severity"].map(SEV.index)
df = df.sort_values(["_i", "dataset", "model", "_s", "method"]).reset_index(drop=True)


def f(x, d=4):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def pfmt(x):
    return "n/a" if pd.isna(x) else ("<0.001" if x < 0.001 else f"{x:.3f}")


md = []
md.append("# Benchmark results\n")
md.append("Produced by `scripts/run_benchmark.py` and `scripts/summarize_benchmark.py` with the DQ4ML-Core engine "
          "(CPython). Every value comes from training real models; nothing here is estimated or hand-edited. "
          "The full per-experiment data is in [`benchmark.csv`](benchmark.csv).\n")
v = meta["versions"]
md.append(f"- **Experiments:** {meta['experiments']} ({meta['failed']} failed), each with **{meta['repeats']} runs** "
          f"(seeds {meta['seed']}–{meta['seed'] + meta['repeats'] - 1}); test fraction {meta['test_size']}; SHAP off.")
md.append(f"- **Generated:** {meta['generated_at']} (UTC).")
md.append("- **Libraries:** " + ", ".join(f"{k} {val}" for k, val in v.items() if k not in ("engine", "platform")) + ".")
md.append(f"- **Random forest:** {meta['rf_params']['n_estimators']} trees, other parameters at their defaults; "
          "logistic and linear regression at defaults (C = 1).")
md.append("- **Severity presets:** missing values 5 / 10 / 20% of training cells; outliers 5 / 10 / 20% of training rows "
          "(μ ± 5σ); imbalance ratio 2:1 / 5:1 / 10:1.")
md.append("- **Metrics:** F1 of the positive (minority) class for classification, RMSE for regression. "
          "Values are means over runs (medians for groups marked †); *gain* = improvement of remediated over corrupted, in % of the baseline value "
          "(positive = better); *p* = Wilcoxon signed-rank over the 7 paired runs, corrupted vs remediated, Holm-adjusted. "
          "With 7 runs the smallest possible Holm-adjusted p is 3 × 2/2⁷ ≈ 0.047, reached when all 7 runs move in the same direction.\n")
ds = (df.groupby(["dataset", "task"]).agg(rows=("test_rows", "first")).reset_index())
md.append("| Dataset | Task | Test rows per run |\n|---|---|---|")
for _, r in ds.iterrows():
    md.append(f"| {r['dataset']} | {r['task']} | {int(r['rows'])} |")
md.append("")

if skewed_groups:
    md.append("† **Median used.** For " + ", ".join(f"{d} with {MODEL[m]}" for d, m in sorted(skewed_groups)) +
              ", the mean over runs was dominated by one or two runs (mean and median differ by more than 25%), so "
              "this group is summarised with medians over the 7 runs and recovery is computed from the medians. "
              "The means are still in the CSV (`baseline`, `corrupted`, `remediated`).\n")

# --- Table 1: cost of corruption
md.append("## 1. What the corruption cost\n")
md.append("Primary metric of the corrupted model vs the baseline (same for every remediation method, so one row per setting).\n")
md.append("| Dataset | Model | Issue | Baseline | Low | Medium | High |\n|---|---|---|---|---|---|---|")
cost = df.drop_duplicates(["dataset", "model", "issue", "severity"])
for (d, m, i), g in cost.groupby(["dataset", "model_s", "issue"], sort=False):
    g = g.set_index("severity")
    cells = [f"{f(g.loc[s, 'corrupted'])} ({g.loc[s, 'cost_pct']:+.1f}%)" if s in g.index else "–" for s in SEV]
    md.append(f"| {d} | {m} | {i} | {f(g['baseline'].iloc[0])} {g['metric'].iloc[0].upper()} | " + " | ".join(cells) + " |")
md.append("\nPercentages are the change relative to baseline, signed so that negative means worse.\n")

# --- Table 2: per method summary
md.append("## 2. Remediation methods across all settings\n")
md.append("For each method: in how many settings (dataset × model × severity) the remediated model was significantly better "
          "or worse than the corrupted one (Holm-adjusted Wilcoxon p < 0.05 over 7 runs), the median gain, and the median "
          "recovery where recovery is defined (corruption caused a measurable loss).\n")
md.append("| Issue | Method | Settings | Sig. better | Sig. worse | Median gain | Recovery defined | Median recovery |\n|---|---|---|---|---|---|---|---|")
MORDER = list(METHOD.values())
for (i, m), g in sorted(df.groupby(["issue", "method_s"]), key=lambda kv: (ISSUES.index(kv[0][0]), MORDER.index(kv[0][1]))):
    rec = g["recovery_pct"].dropna()
    md.append(f"| {i} | {m} | {len(g)} | {int(g['sig_better'].sum())} | {int(g['sig_worse'].sum())} | {g['gain_pct'].median():+.2f}% | "
              f"{len(rec)} | {'–' if rec.empty else f'{rec.median():.0f}%'} |")
md.append("")

# --- Table 3: detailed per setting at high severity
md.append("## 3. High severity, every method\n")
md.append("| Dataset | Model | Issue | Method | Baseline | Corrupted | Remediated | Gain | Recovery | p |\n|---|---|---|---|---|---|---|---|---|---|")
hi = df[df["severity"] == "high"]
for _, r in hi.iterrows():
    rec = "–" if pd.isna(r["recovery_pct"]) else f"{r['recovery_pct']:.0f}%"
    md.append(f"| {r['dataset']} | {r['model_s']} | {r['issue']} | {r['method_s']} | {f(r['baseline'])} | {f(r['corrupted'])} | "
              f"{f(r['remediated'])} | {r['gain_pct']:+.2f}% | {rec} ({str(r['recovery_status']).replace('_', ' ')}) | {pfmt(r['wilcoxon_p_holm_corr_vs_rem'])} |")
md.append("")

# --- refused settings
if len(refused):
    md.append("## 4. Settings the platform refused\n")
    md.append("The engine refuses a remediation that would discard too much data instead of returning a misleading number. "
              "These settings are part of the result: they show where a technique is not usable.\n")
    md.append("| Dataset | Model | Issue | Severity | Method | Reason |\n|---|---|---|---|---|---|")
    for _, r in refused.assign(_s=refused["severity"].map(SEV.index)).sort_values(["dataset", "model", "issue", "_s"]).iterrows():
        md.append(f"| {r['dataset']} | {r['model_s']} | {r['issue']} | {r['severity']} | {METHOD.get(r['method'], r['method'])} | {r['error']} |")
    md.append("")

# --- figures
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COL = {"baseline": "#64748b", "corrupted": "#e11d48", "remediated": "#0d9488"}
SHORT = {"breast_cancer": "Breast Cancer", "adult": "Adult", "wine_red": "Wine Quality", "california": "California"}
MCOL = dict(zip(METHOD.values(), ["#2563eb", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#a16207",
                                   "#2563eb", "#16a34a", "#9333ea", "#2563eb", "#16a34a", "#9333ea"]))

# fig 1: corruption cost by severity
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
for ax, issue in zip(axes, ["missing", "outliers", "imbalance"]):
    g = cost[cost["issue"] == issue]
    for (d, m), gg in g.groupby(["dataset_key", "model_s"]):
        gg = gg.set_index("severity").reindex(SEV)
        ax.plot(SEV, gg["cost_pct"], marker="o", label=f"{SHORT[d]} · {m}")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_title({"missing": "Missing values", "outliers": "Outliers", "imbalance": "Class imbalance"}[issue])
    ax.set_xlabel("severity")
axes[0].set_ylabel("corrupted vs baseline (% of baseline)")
handles, labels = [], []
for ax in axes:
    h, lab = ax.get_legend_handles_labels()
    for hh, ll in zip(h, lab):
        if ll not in labels:
            handles.append(hh)
            labels.append(ll)
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(os.path.join(OUT, "figures", "fig1-corruption-cost.png"))
plt.close(fig)

# fig 2: gain distribution per method
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"width_ratios": [6, 3, 3]})
for ax, issue in zip(axes, ["missing", "outliers", "imbalance"]):
    g = df[df["issue"] == issue]
    methods = [m for m in MORDER if m in set(g["method_s"])]
    data = [g[g["method_s"] == m]["gain_pct"].values for m in methods]
    ax.boxplot(data, tick_labels=methods, showfliers=True, flierprops={"markersize": 3})
    for k, m in enumerate(methods):
        y = g[g["method_s"] == m]["gain_pct"].values
        ax.scatter(np.full(len(y), k + 1) + np.random.default_rng(0).uniform(-0.15, 0.15, len(y)), y, s=6, alpha=0.5, color=COL["remediated"])
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_title({"missing": "Missing values", "outliers": "Outliers", "imbalance": "Class imbalance"}[issue])
    ax.tick_params(axis="x", rotation=30)
axes[0].set_ylabel("remediated vs corrupted (% of baseline)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figures", "fig2-remediation-gain.png"))
plt.close(fig)

# fig 3: severity curves, Breast Cancer + Adult, logistic regression, missing values
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, d in zip(axes, ["breast_cancer", "adult"]):
    g = df[(df["dataset_key"] == d) & (df["model"] == "logistic_regression") & (df["issue"] == "missing")]
    if g.empty:
        continue
    b = g.drop_duplicates("severity").set_index("severity").reindex(SEV)
    ax.plot(SEV, b["baseline"], color=COL["baseline"], lw=2, ls="--", label="baseline")
    ax.plot(SEV, b["corrupted"], color=COL["corrupted"], lw=2, marker="o", label="corrupted")
    for m in [m for m in MORDER if m in set(g["method_s"])]:
        gg = g[g["method_s"] == m].set_index("severity").reindex(SEV)
        ax.plot(SEV, gg["remediated"], marker="o", ms=3, lw=1.2, color=MCOL[m], label=m)
    ax.set_title(f"{SHORT[d]} · logistic regression")
    ax.set_ylabel("F1 (mean of 7 runs)")
    ax.set_xlabel("severity")
handles, labels = {}, {}
for ax in axes:
    for h, lab in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(lab, h)
axes[1].legend(list(handles.values()), list(handles.keys()), fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figures", "fig3-missing-severity.png"))
plt.close(fig)

md.append("## Figures\n")
md.append("![Corruption cost](figures/fig1-corruption-cost.png)\n\n*Figure 1. Change of the primary metric caused by each corruption, by severity.*\n")
md.append("![Remediation gain](figures/fig2-remediation-gain.png)\n\n*Figure 2. Gain of each remediation over the corrupted model across all settings (each dot = one dataset × model × severity).*\n")
md.append("![Missing-value severity](figures/fig3-missing-severity.png)\n\n*Figure 3. F1 by missing-value severity for every imputation method (logistic regression). Methods the engine refused (Section 4) have no point.*\n")
open(os.path.join(OUT, "README.md"), "w").write("\n".join(md) + "\n")
print("wrote", os.path.join(OUT, "README.md"), len(df), "experiments")
