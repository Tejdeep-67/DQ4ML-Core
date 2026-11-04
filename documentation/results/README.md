# Benchmark results

Produced by `scripts/run_benchmark.py` and `scripts/summarize_benchmark.py` with the DQ4ML-Core engine (CPython). Every value comes from training real models; nothing here is estimated or hand-edited. The full per-experiment data is in [`benchmark.csv`](benchmark.csv).

- **Experiments:** 252 (0 failed), each with **7 runs** (seeds 42–48); test fraction 0.2; SHAP off.
- **Generated:** 2026-11-04T09:41:12Z (UTC).
- **Libraries:** dq4ml 1.0.0, python 3.11.16, numpy 2.2.5, pandas 2.3.3, scikit-learn 1.7.0, scipy 1.14.1, imbalanced-learn 0.14.0, runtime cpython (Linux).
- **Random forest:** 100 trees, other parameters at their defaults; logistic and linear regression at defaults (C = 1).
- **Severity presets:** missing values 5 / 10 / 20% of training cells; outliers 5 / 10 / 20% of training rows (μ ± 5σ); imbalance ratio 2:1 / 5:1 / 10:1.
- **Metrics:** F1 of the positive (minority) class for classification, RMSE for regression. Values are means over runs (medians for groups marked †); *gain* = improvement of remediated over corrupted, in % of the baseline value (positive = better); *p* = Wilcoxon signed-rank over the 7 paired runs, corrupted vs remediated, Holm-adjusted. With 7 runs the smallest possible Holm-adjusted p is 3 × 2/2⁷ ≈ 0.047, reached when all 7 runs move in the same direction.

| Dataset | Task | Test rows per run |
|---|---|---|
| Adult Income (10,000-row sample) | classification | 2000 |
| Breast Cancer Wisconsin (Diagnostic) | classification | 114 |
| California Housing (5,000-row sample) | regression | 1000 |
| Wine Quality (red) | regression | 320 |

† **Median used.** For California Housing (5,000-row sample) with LinReg, the mean over runs was dominated by one or two runs (mean and median differ by more than 25%), so this group is summarised with medians over the 7 runs and recovery is computed from the medians. The means are still in the CSV (`baseline`, `corrupted`, `remediated`).

## 1. What the corruption cost

Primary metric of the corrupted model vs the baseline (same for every remediation method, so one row per setting).

| Dataset | Model | Issue | Baseline | Low | Medium | High |
|---|---|---|---|---|---|---|
| Adult Income (10,000-row sample) | LogReg | missing | 0.6564 F1 | 0.6727 (+2.5%) | 0.6748 (+2.8%) | 0.6772 (+3.2%) |
| Adult Income (10,000-row sample) | RF | missing | 0.6679 F1 | 0.6706 (+0.4%) | 0.6799 (+1.8%) | 0.6817 (+2.1%) |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | 0.9614 F1 | 0.9381 (-2.4%) | 0.9076 (-5.6%) | 0.8260 (-14.1%) |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | 0.9447 F1 | 0.9404 (-0.5%) | 0.9347 (-1.1%) | 0.9295 (-1.6%) |
| California Housing (5,000-row sample) | LinReg † | missing | 0.7327 RMSE | 0.8206 (-12.0%) | 0.8538 (-16.5%) | 0.9093 (-24.1%) |
| California Housing (5,000-row sample) | RF | missing | 0.5494 RMSE | 0.5644 (-2.7%) | 0.5792 (-5.4%) | 0.6054 (-10.2%) |
| Wine Quality (red) | LinReg | missing | 0.6550 RMSE | 0.6957 (-6.2%) | 0.7114 (-8.6%) | 0.7320 (-11.8%) |
| Wine Quality (red) | RF | missing | 0.5823 RMSE | 0.5922 (-1.7%) | 0.5976 (-2.6%) | 0.6157 (-5.7%) |
| Adult Income (10,000-row sample) | LogReg | imbalance | 0.6564 F1 | – | 0.6077 (-7.4%) | 0.4718 (-28.1%) |
| Adult Income (10,000-row sample) | RF | imbalance | 0.6679 F1 | – | 0.6196 (-7.2%) | 0.5100 (-23.6%) |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | imbalance | 0.9614 F1 | 0.9589 (-0.3%) | 0.9368 (-2.6%) | 0.9338 (-2.9%) |
| Breast Cancer Wisconsin (Diagnostic) | RF | imbalance | 0.9447 F1 | 0.9340 (-1.1%) | 0.9061 (-4.1%) | 0.8749 (-7.4%) |
| Adult Income (10,000-row sample) | LogReg | outliers | 0.6564 F1 | 0.6188 (-5.7%) | 0.6117 (-6.8%) | 0.6060 (-7.7%) |
| Adult Income (10,000-row sample) | RF | outliers | 0.6679 F1 | 0.6504 (-2.6%) | 0.6440 (-3.6%) | 0.6349 (-4.9%) |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | outliers | 0.9614 F1 | 0.9328 (-3.0%) | 0.9153 (-4.8%) | 0.8967 (-6.7%) |
| Breast Cancer Wisconsin (Diagnostic) | RF | outliers | 0.9447 F1 | 0.9395 (-0.5%) | 0.9430 (-0.2%) | 0.9152 (-3.1%) |
| California Housing (5,000-row sample) | LinReg † | outliers | 0.7327 RMSE | 0.9232 (-26.0%) | 1.0086 (-37.7%) | 1.0717 (-46.3%) |
| California Housing (5,000-row sample) | RF | outliers | 0.5494 RMSE | 0.5631 (-2.5%) | 0.5808 (-5.7%) | 0.6244 (-13.6%) |
| Wine Quality (red) | LinReg | outliers | 0.6550 RMSE | 0.6870 (-4.9%) | 0.7227 (-10.3%) | 0.7553 (-15.3%) |
| Wine Quality (red) | RF | outliers | 0.5823 RMSE | 0.5974 (-2.6%) | 0.6095 (-4.7%) | 0.6300 (-8.2%) |

Percentages are the change relative to baseline, signed so that negative means worse.

## 2. Remediation methods across all settings

For each method: in how many settings (dataset × model × severity) the remediated model was significantly better or worse than the corrupted one (Holm-adjusted Wilcoxon p < 0.05 over 7 runs), the median gain, and the median recovery where recovery is defined (corruption caused a measurable loss).

| Issue | Method | Settings | Sig. better | Sig. worse | Median gain | Recovery defined | Median recovery |
|---|---|---|---|---|---|---|---|
| missing | Mean | 24 | 5 | 3 | +0.53% | 17 | 78% |
| missing | Median | 24 | 6 | 4 | +0.88% | 17 | 74% |
| missing | Mode | 24 | 5 | 3 | -0.11% | 17 | 16% |
| missing | KNN | 24 | 5 | 4 | +1.80% | 17 | 87% |
| missing | Drop rows | 4 | 1 | 1 | +2.25% | 4 | 22% |
| missing | Drop columns | 6 | 0 | 3 | -15.51% | 4 | -280% |
| imbalance | Oversample | 10 | 5 | 0 | +2.07% | 9 | 75% |
| imbalance | Undersample | 10 | 4 | 0 | +1.88% | 9 | 34% |
| imbalance | SMOTE | 10 | 3 | 0 | +2.32% | 9 | 64% |
| outliers | IQR cap | 24 | 3 | 5 | +0.16% | 22 | 5% |
| outliers | Median repl. | 24 | 7 | 4 | +2.03% | 22 | 33% |

## 3. High severity, every method

| Dataset | Model | Issue | Method | Baseline | Corrupted | Remediated | Gain | Recovery | p |
|---|---|---|---|---|---|---|---|---|---|
| Adult Income (10,000-row sample) | LogReg | missing | KNN | 0.6564 | 0.6772 | 0.6497 | -4.18% | – (no degradation) | 0.047 |
| Adult Income (10,000-row sample) | LogReg | missing | Mean | 0.6564 | 0.6772 | 0.6522 | -3.80% | – (no degradation) | 0.047 |
| Adult Income (10,000-row sample) | LogReg | missing | Median | 0.6564 | 0.6772 | 0.6586 | -2.83% | – (no degradation) | 0.047 |
| Adult Income (10,000-row sample) | LogReg | missing | Mode | 0.6564 | 0.6772 | 0.6626 | -2.22% | – (no degradation) | 0.047 |
| Adult Income (10,000-row sample) | RF | missing | KNN | 0.6679 | 0.6817 | 0.6687 | -1.96% | – (no degradation) | 0.047 |
| Adult Income (10,000-row sample) | RF | missing | Mean | 0.6679 | 0.6817 | 0.6661 | -2.35% | – (no degradation) | 0.062 |
| Adult Income (10,000-row sample) | RF | missing | Median | 0.6679 | 0.6817 | 0.6692 | -1.88% | – (no degradation) | 0.062 |
| Adult Income (10,000-row sample) | RF | missing | Mode | 0.6679 | 0.6817 | 0.6693 | -1.86% | – (no degradation) | 0.062 |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | KNN | 0.9614 | 0.8260 | 0.9551 | +13.43% | 95% (partial) | 0.047 |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | Mean | 0.9614 | 0.8260 | 0.9548 | +13.40% | 95% (partial) | 0.047 |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | Median | 0.9614 | 0.8260 | 0.9594 | +13.88% | 99% (partial) | 0.047 |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | Mode | 0.9614 | 0.8260 | 0.9277 | +10.58% | 75% (partial) | 0.047 |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | KNN | 0.9447 | 0.9295 | 0.9403 | +1.14% | 71% (partial) | 1.000 |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | Mean | 0.9447 | 0.9295 | 0.9283 | -0.13% | -8% (harmful) | 1.000 |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | Median | 0.9447 | 0.9295 | 0.9328 | +0.35% | 22% (partial) | 1.000 |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | Mode | 0.9447 | 0.9295 | 0.9389 | +0.99% | 62% (partial) | 0.224 |
| California Housing (5,000-row sample) | LinReg † | missing | KNN | 0.7327 | 0.9093 | 0.7560 | +20.92% | 87% (from medians) | 0.656 |
| California Housing (5,000-row sample) | LinReg † | missing | Mean | 0.7327 | 0.9093 | 0.7701 | +19.00% | 79% (from medians) | 0.594 |
| California Housing (5,000-row sample) | LinReg † | missing | Median | 0.7327 | 0.9093 | 0.7783 | +17.88% | 74% (from medians) | 0.594 |
| California Housing (5,000-row sample) | LinReg † | missing | Mode | 0.7327 | 0.9093 | 1.0085 | -13.54% | -56% (from medians) | 0.688 |
| California Housing (5,000-row sample) | RF | missing | KNN | 0.5494 | 0.6054 | 0.5901 | +2.78% | 27% (partial) | 0.078 |
| California Housing (5,000-row sample) | RF | missing | Mean | 0.5494 | 0.6054 | 0.5911 | +2.60% | 25% (partial) | 0.078 |
| California Housing (5,000-row sample) | RF | missing | Median | 0.5494 | 0.6054 | 0.5907 | +2.67% | 26% (partial) | 0.109 |
| California Housing (5,000-row sample) | RF | missing | Mode | 0.5494 | 0.6054 | 0.5997 | +1.05% | 10% (partial) | 0.578 |
| Wine Quality (red) | LinReg | missing | KNN | 0.6550 | 0.7320 | 0.6536 | +11.97% | 102% (exceeded baseline) | 0.047 |
| Wine Quality (red) | LinReg | missing | Mean | 0.6550 | 0.7320 | 0.6548 | +11.79% | 100% (exceeded baseline) | 0.047 |
| Wine Quality (red) | LinReg | missing | Median | 0.6550 | 0.7320 | 0.6556 | +11.66% | 99% (partial) | 0.047 |
| Wine Quality (red) | LinReg | missing | Mode | 0.6550 | 0.7320 | 0.6596 | +11.05% | 94% (partial) | 0.047 |
| Wine Quality (red) | RF | missing | KNN | 0.5823 | 0.6157 | 0.6031 | +2.16% | 38% (partial) | 0.219 |
| Wine Quality (red) | RF | missing | Mean | 0.5823 | 0.6157 | 0.6058 | +1.69% | 30% (partial) | 0.094 |
| Wine Quality (red) | RF | missing | Median | 0.5823 | 0.6157 | 0.6065 | +1.58% | 27% (partial) | 0.047 |
| Wine Quality (red) | RF | missing | Mode | 0.5823 | 0.6157 | 0.6126 | +0.52% | 9% (partial) | 0.578 |
| Adult Income (10,000-row sample) | LogReg | imbalance | Oversample | 0.6564 | 0.4718 | 0.6769 | +31.26% | 111% (exceeded baseline) | 0.047 |
| Adult Income (10,000-row sample) | LogReg | imbalance | Undersample | 0.6564 | 0.4718 | 0.6725 | +30.58% | 109% (exceeded baseline) | 0.047 |
| Adult Income (10,000-row sample) | LogReg | imbalance | SMOTE | 0.6564 | 0.4718 | 0.6515 | +27.39% | 97% (partial) | 0.047 |
| Adult Income (10,000-row sample) | RF | imbalance | Oversample | 0.6679 | 0.5100 | 0.5784 | +10.24% | 43% (partial) | 0.047 |
| Adult Income (10,000-row sample) | RF | imbalance | Undersample | 0.6679 | 0.5100 | 0.6726 | +24.35% | 103% (exceeded baseline) | 0.047 |
| Adult Income (10,000-row sample) | RF | imbalance | SMOTE | 0.6679 | 0.5100 | 0.5990 | +13.33% | 56% (partial) | 0.047 |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | imbalance | Oversample | 0.9614 | 0.9338 | 0.9544 | +2.14% | 75% (partial) | 0.047 |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | imbalance | Undersample | 0.9614 | 0.9338 | 0.9298 | -0.42% | -15% (harmful) | 0.688 |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | imbalance | SMOTE | 0.9614 | 0.9338 | 0.9523 | +1.92% | 67% (partial) | 0.149 |
| Breast Cancer Wisconsin (Diagnostic) | RF | imbalance | Oversample | 0.9447 | 0.8749 | 0.8746 | -0.03% | -0% (harmful) | n/a |
| Breast Cancer Wisconsin (Diagnostic) | RF | imbalance | Undersample | 0.9447 | 0.8749 | 0.8986 | +2.51% | 34% (partial) | 0.297 |
| Breast Cancer Wisconsin (Diagnostic) | RF | imbalance | SMOTE | 0.9447 | 0.8749 | 0.8976 | +2.40% | 32% (partial) | n/a |
| Adult Income (10,000-row sample) | LogReg | outliers | IQR cap | 0.6564 | 0.6060 | 0.6088 | +0.43% | 6% (partial) | 0.156 |
| Adult Income (10,000-row sample) | LogReg | outliers | Median repl. | 0.6564 | 0.6060 | 0.6208 | +2.26% | 29% (partial) | 0.047 |
| Adult Income (10,000-row sample) | RF | outliers | IQR cap | 0.6679 | 0.6349 | 0.6148 | -3.02% | -61% (harmful) | 0.047 |
| Adult Income (10,000-row sample) | RF | outliers | Median repl. | 0.6679 | 0.6349 | 0.6063 | -4.29% | -87% (harmful) | 0.047 |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | outliers | IQR cap | 0.9614 | 0.8967 | 0.9103 | +1.41% | 21% (partial) | 0.249 |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | outliers | Median repl. | 0.9614 | 0.8967 | 0.9593 | +6.51% | 97% (partial) | 0.062 |
| Breast Cancer Wisconsin (Diagnostic) | RF | outliers | IQR cap | 0.9447 | 0.9152 | 0.9183 | +0.33% | 11% (partial) | n/a |
| Breast Cancer Wisconsin (Diagnostic) | RF | outliers | Median repl. | 0.9447 | 0.9152 | 0.9396 | +2.59% | 83% (partial) | 0.031 |
| California Housing (5,000-row sample) | LinReg † | outliers | IQR cap | 0.7327 | 1.0717 | 0.9650 | +14.56% | 31% (from medians) | 0.891 |
| California Housing (5,000-row sample) | LinReg † | outliers | Median repl. | 0.7327 | 1.0717 | 0.8197 | +34.39% | 74% (from medians) | 0.594 |
| California Housing (5,000-row sample) | RF | outliers | IQR cap | 0.5494 | 0.6244 | 0.6279 | -0.65% | -5% (harmful) | 0.078 |
| California Housing (5,000-row sample) | RF | outliers | Median repl. | 0.5494 | 0.6244 | 0.6061 | +3.32% | 24% (partial) | 0.047 |
| Wine Quality (red) | LinReg | outliers | IQR cap | 0.6550 | 0.7553 | 0.7164 | +5.94% | 39% (partial) | 0.047 |
| Wine Quality (red) | LinReg | outliers | Median repl. | 0.6550 | 0.7553 | 0.6721 | +12.70% | 83% (partial) | 0.047 |
| Wine Quality (red) | RF | outliers | IQR cap | 0.5823 | 0.6300 | 0.6288 | +0.22% | 3% (partial) | 0.375 |
| Wine Quality (red) | RF | outliers | Median repl. | 0.5823 | 0.6300 | 0.6126 | +2.99% | 36% (partial) | 0.047 |

## 4. Settings the platform refused

The engine refuses a remediation that would discard too much data instead of returning a misleading number. These settings are part of the result: they show where a technique is not usable.

| Dataset | Model | Issue | Severity | Method | Reason |
|---|---|---|---|---|---|
| Adult Income (10,000-row sample) | LogReg | imbalance | low | Oversample | The training data is already at 3.15:1 for class '>50K', so a 2:1 imbalance cannot be created by removing rows. Choose a higher ratio or another class. |
| Adult Income (10,000-row sample) | LogReg | imbalance | low | Undersample | The training data is already at 3.15:1 for class '>50K', so a 2:1 imbalance cannot be created by removing rows. Choose a higher ratio or another class. |
| Adult Income (10,000-row sample) | LogReg | imbalance | low | SMOTE | The training data is already at 3.15:1 for class '>50K', so a 2:1 imbalance cannot be created by removing rows. Choose a higher ratio or another class. |
| Adult Income (10,000-row sample) | LogReg | missing | low | Drop rows | Row deletion would remove 55.4% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Adult Income (10,000-row sample) | LogReg | missing | medium | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Adult Income (10,000-row sample) | LogReg | missing | medium | Drop rows | Row deletion would remove 79.5% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Adult Income (10,000-row sample) | LogReg | missing | high | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Adult Income (10,000-row sample) | LogReg | missing | high | Drop rows | Row deletion would remove 96.0% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Adult Income (10,000-row sample) | LogReg | outliers | low | IQR remove | IQR removal would delete 51.1% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Adult Income (10,000-row sample) | LogReg | outliers | medium | IQR remove | IQR removal would delete 63.7% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Adult Income (10,000-row sample) | LogReg | outliers | high | IQR remove | IQR removal would delete 78.5% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Adult Income (10,000-row sample) | RF | imbalance | low | Oversample | The training data is already at 3.15:1 for class '>50K', so a 2:1 imbalance cannot be created by removing rows. Choose a higher ratio or another class. |
| Adult Income (10,000-row sample) | RF | imbalance | low | Undersample | The training data is already at 3.15:1 for class '>50K', so a 2:1 imbalance cannot be created by removing rows. Choose a higher ratio or another class. |
| Adult Income (10,000-row sample) | RF | imbalance | low | SMOTE | The training data is already at 3.15:1 for class '>50K', so a 2:1 imbalance cannot be created by removing rows. Choose a higher ratio or another class. |
| Adult Income (10,000-row sample) | RF | missing | low | Drop rows | Row deletion would remove 55.4% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Adult Income (10,000-row sample) | RF | missing | medium | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Adult Income (10,000-row sample) | RF | missing | medium | Drop rows | Row deletion would remove 79.5% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Adult Income (10,000-row sample) | RF | missing | high | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Adult Income (10,000-row sample) | RF | missing | high | Drop rows | Row deletion would remove 96.0% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Adult Income (10,000-row sample) | RF | outliers | low | IQR remove | IQR removal would delete 51.1% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Adult Income (10,000-row sample) | RF | outliers | medium | IQR remove | IQR removal would delete 63.7% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Adult Income (10,000-row sample) | RF | outliers | high | IQR remove | IQR removal would delete 78.5% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | low | Drop columns | After removing 14 column(s), the remaining incomplete rows are 51.6% of the training data, above the 50% limit. |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | low | Drop rows | Row deletion would remove 80.0% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | medium | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | medium | Drop rows | Row deletion would remove 96.0% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | high | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | missing | high | Drop rows | Row deletion would remove 99.8% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | outliers | low | IQR remove | IQR removal would delete 85.5% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | outliers | medium | IQR remove | IQR removal would delete 97.1% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Breast Cancer Wisconsin (Diagnostic) | LogReg | outliers | high | IQR remove | IQR removal would delete 99.8% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | low | Drop columns | After removing 14 column(s), the remaining incomplete rows are 51.6% of the training data, above the 50% limit. |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | low | Drop rows | Row deletion would remove 80.0% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | medium | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | medium | Drop rows | Row deletion would remove 96.0% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | high | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Breast Cancer Wisconsin (Diagnostic) | RF | missing | high | Drop rows | Row deletion would remove 99.8% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Breast Cancer Wisconsin (Diagnostic) | RF | outliers | low | IQR remove | IQR removal would delete 85.5% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Breast Cancer Wisconsin (Diagnostic) | RF | outliers | medium | IQR remove | IQR removal would delete 97.1% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Breast Cancer Wisconsin (Diagnostic) | RF | outliers | high | IQR remove | IQR removal would delete 99.8% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| California Housing (5,000-row sample) | LinReg | missing | medium | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| California Housing (5,000-row sample) | LinReg | missing | medium | Drop rows | Row deletion would remove 57.2% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| California Housing (5,000-row sample) | LinReg | missing | high | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| California Housing (5,000-row sample) | LinReg | missing | high | Drop rows | Row deletion would remove 82.8% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| California Housing (5,000-row sample) | LinReg | outliers | low | IQR remove | IQR removal would delete 44.5% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| California Housing (5,000-row sample) | LinReg | outliers | medium | IQR remove | IQR removal would delete 62.3% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| California Housing (5,000-row sample) | LinReg | outliers | high | IQR remove | IQR removal would delete 84.6% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| California Housing (5,000-row sample) | RF | missing | medium | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| California Housing (5,000-row sample) | RF | missing | medium | Drop rows | Row deletion would remove 57.2% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| California Housing (5,000-row sample) | RF | missing | high | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| California Housing (5,000-row sample) | RF | missing | high | Drop rows | Row deletion would remove 82.8% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| California Housing (5,000-row sample) | RF | outliers | low | IQR remove | IQR removal would delete 44.5% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| California Housing (5,000-row sample) | RF | outliers | medium | IQR remove | IQR removal would delete 62.3% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| California Housing (5,000-row sample) | RF | outliers | high | IQR remove | IQR removal would delete 84.6% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Wine Quality (red) | LinReg | missing | medium | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Wine Quality (red) | LinReg | missing | medium | Drop rows | Row deletion would remove 70.3% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Wine Quality (red) | LinReg | missing | high | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Wine Quality (red) | LinReg | missing | high | Drop rows | Row deletion would remove 91.2% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Wine Quality (red) | LinReg | outliers | low | IQR remove | IQR removal would delete 56.1% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Wine Quality (red) | LinReg | outliers | medium | IQR remove | IQR removal would delete 75.4% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Wine Quality (red) | LinReg | outliers | high | IQR remove | IQR removal would delete 92.7% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Wine Quality (red) | RF | missing | medium | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Wine Quality (red) | RF | missing | medium | Drop rows | Row deletion would remove 70.3% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Wine Quality (red) | RF | missing | high | Drop columns | Column deletion would remove every feature column. Raise the column threshold or use imputation. |
| Wine Quality (red) | RF | missing | high | Drop rows | Row deletion would remove 91.2% of the training rows, above the 50% safety limit. Raise the limit explicitly or choose an imputation method. |
| Wine Quality (red) | RF | outliers | low | IQR remove | IQR removal would delete 56.1% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Wine Quality (red) | RF | outliers | medium | IQR remove | IQR removal would delete 75.4% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |
| Wine Quality (red) | RF | outliers | high | IQR remove | IQR removal would delete 92.7% of the training rows, above the 30% safety limit. Use capping or median replacement, or raise the limit explicitly. |

## Figures

![Corruption cost](figures/fig1-corruption-cost.png)

*Figure 1. Change of the primary metric caused by each corruption, by severity.*

![Remediation gain](figures/fig2-remediation-gain.png)

*Figure 2. Gain of each remediation over the corrupted model across all settings (each dot = one dataset × model × severity).*

![Missing-value severity](figures/fig3-missing-severity.png)

*Figure 3. F1 by missing-value severity for every imputation method (logistic regression). Methods the engine refused (Section 4) have no point.*

