# DQ4ML-Core: A Controlled Experimental Platform for Data Quality Remediation in Tabular Machine Learning

*Project report — B.Tech Computer Science and Engineering (Data Science), RVR & JC College of Engineering, Guntur.*

This report documents the system as implemented in this repository. Section 19 reports
experiments that were actually run with the platform; every number in it can be
reproduced with `scripts/run_benchmark.py` and is stored in
[`results/benchmark.csv`](results/benchmark.csv). Features that are not implemented are
listed only in Section 21 and are marked as future work.

---

> **2026 Paper-Alignment Update (v2.0):** DQ4ML-Core has been upgraded to fully match the team's IEEE-format paper *"Evaluating Data Quality Remediation for Machine Learning on Tabular Data"* (Surya, Nelavalli, Kumar, Tejdeep — RVR & JC College of Engineering). The Controlled Experiments runner (`backend/dq4ml/paper_study.py`) now natively supports all **four data quality issues** (Missing Values, Outliers, Duplicate Records, Mislabeled Data), **Low (5%) / Medium (10%) / High (20%)** severities, **two remediation strategies per issue (Strategy 1 vs Strategy 2)**, all **five classification models** including **XGBoost (`xgboost==2.1.4`)** in both FastAPI and Pyodide browser runtimes, all **five evaluation metrics** (Accuracy, Precision, Recall, F1-score, ROC-AUC), and **paired statistical testing at α = 0.05** (paired t-test & Wilcoxon signed-rank). See [`documentation/viva-and-learning-guide.md`](viva-and-learning-guide.md) for the complete architecture, methodology, verified runs, and viva Q&A.

## 1. Abstract

Real-world tables used to train machine learning models routinely contain missing values,
skewed class distributions and outliers. Whether and how much these problems hurt a model,
and whether a given repair actually helps, depends on the dataset, the severity of the
problem, the repair technique and the learning algorithm. DQ4ML-Core is a web platform for
studying these interactions under controlled conditions. A user uploads a CSV file, the
platform profiles it, and an experiment then injects one data quality problem — missing
values, class imbalance or outliers — into the training partition at a chosen severity,
applies one of twelve remediation techniques fitted on the training data only, and trains
the same model three times: on clean data (baseline), on corrupted data and on remediated
data. All three models are evaluated on the same untouched test rows. The platform reports
classification or regression metrics, a guarded recovery percentage, McNemar and Wilcoxon
tests with Holm correction, and SHAP explanations, and stores every experiment for later
comparison. The same Python engine runs behind a FastAPI service and, compiled to
WebAssembly with Pyodide, entirely inside the browser, which allows the platform to be
hosted as a static site while still training real scikit-learn models. A benchmark of
252 experiments on four public datasets illustrates the kind of evidence the platform
produces (Section 19).

## 2. Introduction

Machine learning research usually evaluates algorithms on curated benchmark datasets,
while practitioners spend much of their time on the data itself: filling gaps, rebalancing
classes and handling extreme values. The choice of remediation is often made by habit
(e.g. "impute with the mean", "always apply SMOTE") rather than by measurement. Measuring
the effect of a remediation technique properly is not trivial: the corruption must be known
and controlled, the evaluation data must stay clean, and pre-processing must not leak
information from the test set into training.

DQ4ML-Core packages such a measurement protocol into an interactive tool. It is aimed at
students and researchers who want to answer questions of the form *"For this dataset and
this model, how much does 10% missingness cost, and does KNN imputation recover more of it
than median imputation?"* — and to answer them with real predictions, repeated runs and
statistical tests rather than a single accuracy number.

## 3. Problem statement

Given a tabular dataset *D*, a model family *M*, a data quality issue *q* with severity *s*,
and a remediation technique *r*, estimate

- the performance lost when *M* is trained on data affected by *q* at severity *s*, and
- the fraction of that loss recovered when *r* is applied before training,

such that (i) the test data is identical and clean for all compared models, (ii) no
statistic used for pre-processing or remediation is computed on test data, (iii) the
uncertainty of the estimate is visible (repeated runs, significance tests), and (iv) the
result is reproducible from a saved configuration.

## 4. Research motivation

- Data quality problems are among the most common causes of poor model performance in
  practice, and remediation is a standard step of every data science pipeline.
- Published comparisons (e.g. Budach et al., 2022) show that the effect of a problem
  depends strongly on the algorithm and dataset, which argues for measuring rather than
  assuming.
- Existing tools either profile data (without measuring downstream effects) or run fixed
  offline benchmarks (without letting a user test their own data). An interactive, leakage-safe
  and statistically careful tool fills the gap between the two.
- The team's accompanying conference paper studies remediation strategies at low, medium and
  high degradation levels; the platform provides the reproducible experimental machinery for
  that kind of study.

## 5. Research objectives

1. Build an automated profiling system for uploaded tabular datasets (types, missingness,
   distributions, outliers, class balance, target suitability).
2. Detect data quality issues already present in the data.
3. Inject controlled data quality problems — missing values, class imbalance, outliers — at
   configurable severity, into training data only.
4. Implement multiple remediation techniques per problem, fitted without test-set leakage.
5. Train and evaluate classification and regression models under identical conditions.
6. Compare baseline, corrupted and remediated performance on the same clean test split and
   quantify recovery without misleading percentages.
7. Assess statistical significance with tests appropriate to paired predictions and to repeated
   runs, and say clearly when evidence is insufficient.
8. Provide SHAP explanations where technically appropriate.
9. Save experiments so they can be revisited, refreshed and compared.

## 6. Literature review guidance

The following topics and sources frame the work. Students extending the review should read
the primary sources listed in Section 23.

- **Data quality dimensions and their effect on ML.** Budach et al. (2022) inject six
  data quality dimensions (consistent representation, completeness, feature accuracy, target
  accuracy, uniqueness, target class balance) into benchmark datasets at increasing levels and
  measure 15 algorithms; their main observation is that sensitivity differs widely between
  algorithms and dimensions. Their DQ4AI code base was used as a conceptual reference.
- **Missing data.** Rubin (1976) introduced the MCAR / MAR / MNAR mechanisms; this platform
  simulates MCAR only. Imputation by mean/median/mode and KNN (Troyanskaya et al., 2001) are
  the baselines implemented here.
- **Class imbalance.** Random over- and undersampling and SMOTE (Chawla et al., 2002) are the
  standard resampling approaches; imbalanced-learn (Lemaître et al., 2017) implements them.
- **Outliers.** Tukey's IQR fences (Tukey, 1977) remain the most common univariate rule.
- **Evaluating classifiers.** McNemar's test (McNemar, 1947; Dietterich, 1998) compares two
  classifiers on the same test set; Demšar (2006) recommends the Wilcoxon signed-rank test
  (Wilcoxon, 1945) for comparisons over repeated runs; Holm (1979) controls the family-wise
  error rate.
- **Explainability.** SHAP (Lundberg and Lee, 2017) and exact TreeSHAP for tree ensembles
  (Lundberg et al., 2020).

Questions a review can address: how do results change between MCAR and MAR missingness?
When does resampling help threshold-dependent metrics but not ROC-AUC? Which algorithms are
robust to outliers and why?

## 7. Existing system

The project started from the team's earlier prototype ("Major-Project"), which is preserved
unchanged in the first commit of this repository. It already had a profiler, corruption and
remediation classes, a FastAPI service, an SQLite database and a React interface. Reviewing it
showed problems that made its numbers unreliable for research use:

- **Corruption before the split.** The whole dataset was corrupted and remediated first and
  only then split, so the test rows were also corrupted (and, for remediation, statistics
  were computed on rows later used for testing). Baseline, corrupted and remediated models
  were therefore not evaluated on the same clean test set.
- **One run only.** Each condition was trained once, with no estimate of variability and no
  test across runs.
- **Result pages were not refresh-safe** and depended on in-memory state.
- **Hosting.** The FastAPI + scikit-learn backend cannot run on a static host such as
  Netlify, so the deployed site could not run experiments.

General-purpose alternatives have similar gaps: data profiling libraries report quality issues
but do not measure their downstream effect; offline benchmark code such as DQ4AI measures the
effect but is not interactive and cannot be pointed at a user's own CSV.

## 8. Proposed system

DQ4ML-Core replaces the prototype's core with a new engine (`backend/dq4ml`) and a new
interface while keeping the prototype's goals and technology choices (Python, scikit-learn,
FastAPI, SQLite, React):

- a fixed experimental protocol: split first, corrupt and remediate only the training part,
  fit pre-processing inside each model pipeline, evaluate all three conditions on one
  fingerprinted clean test set (Section 10);
- repeated runs with different seeds, aggregated with mean, standard deviation and median;
- a recovery percentage that is only reported when the corruption caused a measurable loss;
- paired significance tests on predictions and across runs, Holm-corrected, with explicit
  "insufficient evidence" messages;
- exact SHAP for tree and linear models and Kernel SHAP otherwise, implemented without the
  compiled `shap` package so that it also runs in the browser;
- persistent history, refresh-safe result pages, multi-experiment comparison and one-click
  studies;
- two execution modes from one code base: the FastAPI service, and a Pyodide web worker that
  makes the hosted site fully functional.

## 9. System architecture

The architecture, including component and workflow diagrams, the database schema and the API,
is documented in [architecture.md](architecture.md). In short:

```mermaid
flowchart LR
    UI[React UI] -->|engine interface| E{VITE_ENGINE}
    E -->|server| API[FastAPI] --> PKG[dq4ml package] --> DB[(SQLite)]
    E -->|browser| W[Pyodide web worker] --> PKG2[same dq4ml package] --> IDB[(SQLite in IndexedDB)]
```

## 10. Methodology

Each experiment executes the following procedure *R* times (runs), with seed
*s<sub>r</sub> = s + r − 1*:

1. **Preparation.** Rows with a missing target are dropped. Columns inferred (or set by the
   user) as identifiers, constants or excluded are removed. Features are typed numeric or
   categorical.
2. **Split.** A train/test split with the chosen test fraction (default 20%), stratified by
   class for classification, using seed *s<sub>r</sub>*. A fingerprint of the test row indices is stored.
3. **Natural missing values.** Missing values already present in the file are imputed
   (median for numeric, mode for categorical) with statistics from the training part only, so
   that the baseline is defined on complete data.
4. **Corruption.** A copy of the training part is corrupted (Section 12). The test part is never modified.
5. **Corrupted condition.** For missing values, the corrupted model receives the data with a
   constant placeholder (0 for numeric, `__missing__` for categorical columns) — the minimal
   treatment that lets every model train; for imbalance and outliers it receives the corrupted
   data as is.
6. **Remediation.** The chosen technique is fitted on the corrupted training data and applied to it (Section 13).
7. **Training.** The same model class with the same hyper-parameters and seed is trained on
   the clean, corrupted and remediated training sets. Scaling (for linear, distance and kernel
   models) and one-hot encoding are pipeline steps, so they are fitted on each condition's own
   training data.
8. **Evaluation.** All three models predict the same clean test rows; metrics are computed from
   these predictions.

After the runs, metrics are aggregated (mean, standard deviation, median, min, max), recovery is
computed from the means, statistical tests are run (Section 17) and SHAP values are computed for
the three run-1 models on a seeded random sample of test rows that is identical for all three
(Section 18). The normalised configuration, dataset checksum, library versions and all results
are stored.

## 11. Data quality issues

| Issue | Definition used | Typical real-world cause |
|---|---|---|
| Missing values | a feature cell has no value | sensor dropouts, optional form fields, failed joins |
| Class imbalance | the majority : minority class ratio is large | rare events (fraud, disease), sampling bias |
| Outliers | a numeric value far outside the bulk of its distribution | entry errors, unit mistakes, faulty sensors, genuine extremes |

The profiler reports all three for the uploaded data (missing cells per column and their
pattern, class distribution and imbalance ratio, values beyond the IQR fences), together with
duplicates and identifier/constant columns.

## 12. Corruption techniques

All corruption is applied to the training partition only, with a seeded random generator, and
reported (requested vs achieved severity, affected columns, cells and rows).

- **Missing values (MCAR).** A fraction *p* of the cells of the selected feature columns is
  set to missing. *Random*: cells chosen uniformly over all selected cells. *Column-wise*:
  the same fraction in every selected column. Presets: low 5%, medium 10%, high 20%.
- **Class imbalance.** Rows of one class (default: the smallest) are removed at random from the
  training partition until the majority : minority ratio reaches *k*. Presets: 2:1, 5:1, 10:1.
  The request is rejected if the ratio is already exceeded or cannot be reached with at least
  two rows of the reduced class.
- **Outliers.** A fraction *p* of training rows is selected per column and their values replaced
  by an extreme value. *Extreme-value* method: μ ± *m*·σ (default *m* = 5). *IQR* method:
  Q3 + *m*·IQR or Q1 − *m*·IQR (default *m* = 3). The sign is random. Presets: 5%, 10%, 20% of rows.

## 13. Remediation algorithms

All techniques are fitted on the corrupted training data only.

| Issue | Technique | Details |
|---|---|---|
| Missing | Mean imputation | numeric: training mean; categorical: mode |
| | Median imputation | numeric: training median; categorical: mode |
| | Mode imputation | most frequent training value per column |
| | KNN imputation | *k* nearest neighbours (default 5) on standardised numeric + one-hot categorical features; categories recovered from the imputed one-hot block |
| | Row deletion | remove training rows with any missing value; refused if more than a set share of rows (default 50%) would be removed |
| | Column deletion | remove columns whose missing share exceeds a threshold, then incomplete rows (same guard) |
| Imbalance | Random oversampling | duplicate minority rows until classes are balanced |
| | Random undersampling | remove majority rows until classes are balanced |
| | SMOTE / SMOTE-NC | synthetic minority rows interpolated between neighbours (SMOTE-NC when categorical features exist); *k* capped at the minority size − 1 |
| Outliers | IQR removal | remove training rows with a value beyond Q1 − 1.5·IQR or Q3 + 1.5·IQR (fences from corrupted training data) |
| | IQR capping | clip values to the fences (winsorisation) |
| | Median replacement | replace values beyond the fences by the training median |

## 14. Machine learning models

| Task | Models (scikit-learn 1.7) | Pre-processing in the pipeline |
|---|---|---|
| Classification | Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbours, Support Vector Machine (RBF, probability outputs) | standardisation for LR, KNN, SVM; one-hot encoding of categorical features |
| Regression | Linear Regression, Decision Tree, Random Forest, K-Nearest Neighbours | standardisation for linear and KNN; one-hot encoding |

Each model exposes a small set of validated hyper-parameters (e.g. *C*, *max_depth*,
*n_estimators*, *k*). The platform refuses a model whose task does not match the target.

## 15. Experimental design

- **Factors:** dataset, data quality issue, severity, remediation technique, model.
- **Controlled:** split seed and test fraction, model hyper-parameters and seed, corruption seed —
  identical across the three conditions within a run.
- **Replication:** *R* runs (1–10) with consecutive seeds; each run re-draws the split, the
  corruption and the model randomness.
- **Response:** the primary metric (default F1 for classification, RMSE for regression) and all
  other metrics.
- **Studies:** a study runs one experiment per level of one factor (remediation method,
  severity or model) with all other factors fixed, and opens them on the comparison page.

## 16. Evaluation metrics

- **Classification:** accuracy, balanced accuracy, precision, recall, F1 (binary: for the
  positive class, by default the minority class; multi-class: macro averages), ROC-AUC
  (binary, or one-vs-rest macro), confusion matrix and per-class scores.
- **Regression:** MAE, MSE, RMSE, R².
- **Recovery.** For a higher-is-better metric
  *recovery = (remediated − corrupted) / (baseline − corrupted) × 100*; for an error metric
  *recovery = (corrupted − remediated) / (corrupted − baseline) × 100*. Recovery is reported
  only if the corruption worsened the metric by more than the smallest measurable change
  (1 / *n*<sub>test</sub> for accuracy-type metrics, 0.5% of the baseline value for errors,
  0.005 for R²). Otherwise the status is *no degradation* or *below noise* and no percentage is
  shown. Above 100% is labelled *exceeded baseline*, below 0% *harmful*.

## 17. Statistical analysis

- **Per test row, run 1.** Classification: McNemar's test on the 2×2 table of correct/incorrect
  predictions of two models; exact binomial version when there are fewer than 25 discordant
  pairs, χ² with continuity correction otherwise; not applicable when there are no discordant
  pairs. Regression: Wilcoxon signed-rank test on paired absolute errors.
- **Across runs.** Wilcoxon signed-rank test on the paired per-run metric values (declared not
  applicable when the smallest attainable two-sided p-value, 2/2<sup>n</sup> for *n* non-zero
  differences, exceeds α), and a paired t-test with a Shapiro–Wilk normality check.
- **Multiple comparisons.** The three comparisons (baseline–corrupted, corrupted–remediated,
  baseline–remediated) form a family; p-values are Holm-adjusted at α = 0.05.
- **Comparison page.** Pairwise McNemar between remediated models of experiments that share the
  same test rows, and Wilcoxon across runs between experiments with the same seeds.
- **Interpretation.** A non-significant result is reported as "no significant difference was
  detected", never as equivalence. The per-row test describes one split of one dataset.

## 18. Explainability

SHAP values are computed for the three run-1 models on the same seeded sample of test rows.

- **Tree models** (Decision Tree, Random Forest): exact path-dependent TreeSHAP, implemented in
  NumPy from the fitted scikit-learn trees. Inputs are cast to float32 before traversal, as
  scikit-learn does internally, so that every row follows the same branches as in the fitted model.
  Very large forests are explained on fewer rows to stay within a
  compute budget, which is stated in the result.
- **Linear models:** exact linear SHAP, φ<sub>i</sub> = w<sub>i</sub>(x<sub>i</sub> − E[x<sub>i</sub>]), on the
  log-odds scale for logistic regression.
- **KNN and SVM:** Kernel SHAP over feature groups with a summarised background (an
  approximation, labelled as such).

One-hot columns are summed back to their source feature. Every explanation reports its
additivity error (max |f(x) − base − Σφ|). `backend/tests/test_shap.py` checks all three implementations
against the reference `shap` package, which is used only by the test suite, never by the engine. The results page shows mean |SHAP| per feature for the
three conditions side by side and a beeswarm plot per condition.


## 19. Results and discussion

### 19.1 Setup

The benchmark ran 252 experiment configurations through the platform's own engine
(`scripts/run_benchmark.py`, CPython, the same code as the website), each with 7 runs
(seeds 42–48), so every reported value is based on 7 × 3 trained models. Grid: four public
datasets (Breast Cancer Wisconsin and a 10,000-row sample of Adult Income for classification,
red Wine Quality and a 5,000-row sample of California Housing for regression) × two models per
task (logistic/linear regression and random forest with 100 trees) × the applicable issues ×
three severity presets × every remediation technique. SHAP was off to keep the grid tractable.
The engine refused 68 configurations (Section 19.5); the remaining 184 completed and none
failed. The complete tables are in [results/README.md](results/README.md) and the raw values in
[results/benchmark.csv](results/benchmark.csv). Primary metric: F1 of the minority class for
classification, RMSE for regression. *Gain* is the improvement of the remediated over the
corrupted model in % of the baseline value; *p* is the Holm-adjusted Wilcoxon signed-rank test
over the 7 paired runs (with 7 runs the smallest attainable value is ≈ 0.047).

### 19.2 What the corruptions cost

![Corruption cost](results/figures/fig1-corruption-cost.png)

- **Severity matters, and the effect is monotone in most settings.** For example, missing values
  cost logistic regression on Breast Cancer 2.4%, 5.6% and 14.1% of its F1 at 5%, 10% and 20%
  missing cells; outliers raised the random forest's RMSE on California Housing by 2.5%, 5.7% and 13.6%.
- **The model matters as much as the issue.** At high severity, missing values cost the random forest
  on Breast Cancer only 1.6% F1 against 14.1% for logistic regression; outliers cost the forest 3.1%
  against 6.7%. Tree ensembles split on ranks and are far less affected by a constant placeholder or
  by extreme values than linear models.
- **Class imbalance had the largest effects.** At 10:1 the minority-class F1 on Adult fell by 28.1%
  (logistic regression) and 23.6% (random forest).
- **Corruption does not always reduce the primary metric.** On Adult, the F1 of the corrupted models
  was *higher* than the baseline at every missing-value severity (+2.5% to +3.2% for logistic
  regression). A check run of the same configuration (medium severity, median imputation) shows why:
  the corrupted model's recall rose from 0.590 to 0.640 while precision fell from 0.740 to 0.714 and
  ROC-AUC fell from 0.906 to 0.903 — the decision threshold shifted towards the minority class rather
  than the model getting better. The platform reports "corruption caused no loss" in such cases and
  shows no recovery percentage.

### 19.3 Which remediation helped

![Remediation gain](results/figures/fig2-remediation-gain.png)

**Missing values.** On the linear models, imputation recovered almost the entire loss: at 20%
missingness on Breast Cancer (logistic regression) mean, median and KNN imputation recovered 95%, 99%
and 95% of the lost F1 (all p ≈ 0.047, i.e. better in all 7 runs), mode imputation 75%; on Wine Quality
(linear regression) all four imputers recovered 94–102% of the RMSE loss. On the random forests the
corruption cost was small and the imputers' gains were mostly not significant (e.g. Breast Cancer, high
severity: p = 1.0 for KNN, mean and median). Across all 24 settings, KNN had the highest median recovery
(87%), followed by mean (78%) and median (74%) imputation; mode imputation, designed for categorical
data, recovered a median 16% on these mostly numeric datasets.

![Missing-value severity](results/figures/fig3-missing-severity.png)

**Class imbalance.** On Adult every resampling method improved F1 significantly over the corrupted
model in every setting but one (SMOTE with random forest at 5:1, p = 0.094), and several exceeded the
baseline (e.g. 163% recovery for random oversampling with logistic regression at 5:1). This is expected:
Adult is already imbalanced (3.15:1) in its clean form, so rebalancing helps minority-class F1 beyond the
original data. With random forests at 10:1, random undersampling recovered 103% against 43% for
oversampling and 56% for SMOTE — duplicated or interpolated minority rows are easy for deep trees to
memorise. On the small Breast Cancer set (114 test rows) none of the resampling gains was significant
except oversampling with logistic regression at 10:1, and undersampling at 10:1 left only 56 training
rows and made logistic regression slightly worse.

**Outliers.** Median replacement was the more useful treatment: it was significantly better than the
corrupted model in 7 of 24 settings (IQR capping: 3) and recovered, at high severity, 97% of the F1 loss
for logistic regression on Breast Cancer (p = 0.063) and 83% of the RMSE loss for linear regression on
Wine Quality (p ≈ 0.047). It can also hurt: for the random forest on Adult both treatments were
significantly *worse* than doing nothing (−61% and −87% recovery). A plausible explanation, not tested
further, is that the IQR fences of heavy-tailed columns such as `capital-gain` also clip genuine values
that the forest uses. IQR capping
was significantly worse than no treatment in 5 of 24 settings.

**A misleading mean.** For linear regression on California Housing, one of the seven splits (seed 44)
put an extreme test row in front of the model and produced an RMSE of 10.3 against about 0.73 on the
other six, which pulled the baseline mean to 2.10 — and made the corrupted models look better than the
baseline, because the corruption happened to damp that extrapolation. With medians the picture is
coherent (baseline 0.733, corrupted 0.909 at 20% missingness, KNN imputation 0.756). The platform
now shows the median beside the mean and warns when they disagree by more than 25%; the results tables
use medians for this group.

### 19.4 Statistical evidence

Of the 184 completed comparisons, the corrupted-vs-remediated difference was significant after Holm
correction in 71. Most non-significant results came from
the random forests (small corruption losses) and from Breast Cancer (114 test rows, so one changed
prediction moves F1 by roughly 1–2%). Seven runs are the minimum at which the across-run Wilcoxon test can
reach significance with three Holm-corrected comparisons; studies that need finer distinctions should use
the maximum of 10 runs or larger datasets.

### 19.5 Settings the platform refused

The engine refuses a remediation that would discard too much data rather than return a number based on a
small remnant. 68 configurations were refused:

- **IQR outlier removal (all 24 settings).** Removing every training row with a value beyond the IQR fences
  in *any* numeric column would have deleted 44–100% of the training rows (limit 30%). Even at the lowest
  severity, the union of natural tail values across 6–30 numeric columns is large: 85.5% of Breast Cancer's training
  rows have at least one such value after 5% corruption. Row-wise IQR removal over all columns is therefore
  not a usable default for multi-column tabular data; capping or replacement are.
- **Row deletion (20 of 24) and column deletion (18 of 24).** With MCAR missingness spread over all columns,
  the share of complete rows falls as (1 − p)<sup>k</sup>: with 30 columns and 5% missing cells, only about
  21% of rows are complete, so row deletion would remove ~80% of the data. Column deletion uses a default
  threshold of 5% missing per column, so at 10% and 20% missingness every column qualifies and nothing is left.
- **Imbalance at 2:1 on Adult (6).** The clean data is already 3.15:1, so a 2:1 ratio cannot be created by
  removing minority rows.

### 19.6 Summary

The benchmark supports three observations, each limited to the datasets and settings tested:
(1) the cost of a data quality problem depends at least as much on the learning algorithm as on the
severity — random forests lost far less than linear models; (2) simple imputation recovered most of the
missing-value loss for linear models, while on robust models the gains were small and often not
statistically detectable; (3) remediation can harm: outlier treatment hurt the random forest on Adult and
undersampling hurt on a small dataset. These observations echo Budach et al. (2022), who also found strong
algorithm dependence, but they come from a much smaller grid and should be read as an illustration of the
platform rather than as general rankings.


## 20. Limitations

- **Missingness mechanism.** Only MCAR is simulated. Real missingness is often MAR or MNAR,
  where imputation methods can behave very differently.
- **Corrupted-condition definition for missing values.** The untreated condition fills gaps with
  a constant (0 / `__missing__`). Other choices (e.g. model-native missing-value support) would give
  different "corrupted" scores and therefore different recovery percentages.
- **Imbalance by undersampling** also reduces the training-set size, so part of the measured
  effect is a sample-size effect.
- **Univariate outliers.** Outliers are injected and detected per column; multivariate outliers
  are not covered.
- **Scope of conclusions.** Results hold for the dataset, protocol, severity and model tested.
  The benchmark covers four public datasets and two models per task; it is an illustration,
  not a general ranking of techniques.
- **Statistical power.** With small test sets McNemar's test has little power; across-run
  Wilcoxon needs at least six runs, about seven after Holm correction.
- **Browser engine.** The hosted version has lower limits (25 MB, 100,000 rows, 300 SHAP rows),
  needs about 44 MB of files and 10–30 s to start on first visit, and is slower than the server for large forests.
  History is tied to one browser profile and is lost if site data is cleared; only one tab
  can use it at a time.
- **Kernel SHAP** for KNN and SVM is approximate.
- **Mean vs median.** A single unusual split can dominate a mean (Section 19.3); the platform
  shows medians and per-run values for this reason.

## 21. Future enhancements

Not implemented; candidates for future work:

- further issue types studied in the team's paper and in DQ4AI: duplicate records, label noise
  (mislabels), inconsistent representations;
- MAR and MNAR missingness mechanisms and multivariate outlier injection;
- more learners, e.g. gradient boosting (XGBoost / LightGBM), and model-native missing-value handling;
- model-based imputation (iterative / MICE) and outlier detection (Isolation Forest, LOF);
- combined corruptions (several issues at once) and severity curves with confidence bands;
- Friedman / Nemenyi tests for comparing many methods over many datasets (Demšar, 2006);
- export of comparison tables and figures directly from the comparison page;
- optional user accounts with server-side storage for sharing studies within a team.

## 22. Conclusion

DQ4ML-Core turns a careful experimental protocol for data quality research into an interactive
platform. Its design choices — splitting before any corruption, fitting every transformation on
training data only, evaluating all conditions on one fingerprinted clean test set, repeating
runs, guarding the recovery percentage, reporting paired tests with explicit insufficiency
messages, and explaining models with exact SHAP where possible — address the weaknesses found in
the original prototype. Running the same engine on a server and inside the browser makes the
platform both deployable as a static site and reproducible locally. The benchmark shows why such
care matters: the effect of a remediation technique varied with the model, the dataset and the
severity, and several apparent effects disappeared once variability across runs was taken into
account.

## 23. References

1. L. Budach, M. Feuerpfeil, N. Ihde, A. Nathansen, N. Noack, H. Patzlaff, F. Naumann, H. Harmouch. *The Effects of Data Quality on Machine Learning Performance.* arXiv:2207.14529, 2022. Code: https://github.com/HPI-Information-Systems/DQ4AI
2. D. B. Rubin. Inference and missing data. *Biometrika* 63(3), 581–592, 1976.
3. O. Troyanskaya, M. Cantor, G. Sherlock, P. Brown, T. Hastie, R. Tibshirani, D. Botstein, R. B. Altman. Missing value estimation methods for DNA microarrays. *Bioinformatics* 17(6), 520–525, 2001.
4. N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer. SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research* 16, 321–357, 2002.
5. J. W. Tukey. *Exploratory Data Analysis.* Addison-Wesley, 1977.
6. Q. McNemar. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika* 12(2), 153–157, 1947.
7. T. G. Dietterich. Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation* 10(7), 1895–1923, 1998.
8. F. Wilcoxon. Individual comparisons by ranking methods. *Biometrics Bulletin* 1(6), 80–83, 1945.
9. J. Demšar. Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research* 7, 1–30, 2006.
10. S. Holm. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70, 1979.
11. S. M. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems* 30, 2017.
12. S. M. Lundberg, G. Erion, H. Chen, A. DeGrave, J. M. Prutkin, B. Nair, R. Katz, J. Himmelfarb, N. Bansal, S.-I. Lee. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence* 2, 56–67, 2020.
13. F. Pedregosa et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research* 12, 2825–2830, 2011.
14. G. Lemaître, F. Nogueira, C. K. Aridas. Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research* 18(17), 1–5, 2017.
15. Pyodide contributors. Pyodide: Python with the scientific stack, compiled to WebAssembly. https://pyodide.org
16. Datasets: W. Wolberg, O. Mangasarian, N. Street, W. Street. Breast Cancer Wisconsin (Diagnostic), UCI ML Repository, 1995. · B. Becker, R. Kohavi. Adult, UCI ML Repository, 1996. · P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis. Wine Quality, UCI ML Repository, 2009. · R. K. Pace, R. Barry. Sparse spatial autoregressions. *Statistics & Probability Letters* 33(3), 291–297, 1997 (California Housing).
