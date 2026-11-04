# User guide

This guide walks through one complete experiment on the live site
(https://dq4ml-core.netlify.app) or a local copy. The screens are the same in both;
the only difference is where the Python code runs.

## 1. Open the platform

No registration. On the hosted site the header shows **Starting engine** with a progress
bar while the Python runtime loads (about 44 MB of files the first time, cached afterwards). When
the badge reads **Python engine · in browser** you can start. On a local install with the
FastAPI backend the badge reads **FastAPI backend**.

Your datasets and experiments are kept in this browser (hosted) or in the backend's
SQLite database under a random id for this browser (local). Nobody else can see them.
Only one tab can use the local database at a time.

## 2. Load data — *Datasets*

- **Upload a CSV**: drag a file onto the upload box or click it. A header row is required.
  The delimiter (comma, semicolon, tab, pipe) and encoding (UTF-8, Latin-1) are detected.
  Files that are empty, too large, have duplicate or missing column names, or too few rows
  are rejected with a message saying why.
- **Sample datasets**: *Load* imports one of the bundled public datasets with its target
  already set (Breast Cancer, Adult Income 10k, Wine Quality, Diabetes, California Housing).

## 3. Check the data — *Dataset page*

- **Target and task type**: pick the column to predict. The task type is suggested
  (few distinct values → classification) and can be changed. The panel explains when a
  target cannot be used (constant, identifier, a class with fewer than two rows, too many
  classes…). Rows with a missing target are left out of experiments and counted.
- **Profile**: row/feature counts, missing cells, duplicates, the target's class balance or
  distribution, a histogram for every numeric feature with IQR outliers highlighted, and the
  most frequent categories of each categorical feature.
- **Data quality**: issues already present in the file — missing values per column and their
  pattern, potential outliers, class imbalance, excluded identifier/constant columns.
- **Preview**: the first 50 rows exactly as uploaded.
- **Columns & types**: change a column's type (numeric ↔ categorical) or exclude it.

## 4. Configure — *New experiment*

1. **Data quality issue**: missing values, class imbalance (classification only) or outliers
   (needs a numeric feature).
2. **Severity**: low / medium / high presets or a custom value. For missing values and
   outliers this is the share of training cells or rows affected; for imbalance it is the
   majority : minority ratio. Optional: which columns to corrupt, the missingness pattern,
   the outlier method and magnitude, which class to reduce.
3. **Remediation**: the techniques for the chosen issue, with their parameters
   (e.g. *k* for KNN imputation or SMOTE).
4. **Model** and its hyper-parameters.
5. **Settings**: test size, random seed, number of repeated runs, primary metric, positive
   class (binary problems), SHAP on/off and how many test rows to explain, an optional label.
   *Run as a study* runs one experiment per remediation method, severity level or model with
   everything else fixed and opens them side by side.

**Preview** shows, on the first split, how many cells or rows the corruption changes and a few
rows before corruption, after corruption and after remediation. Nothing is saved.

**Run experiment** trains the models; progress messages appear in the bar at the bottom.
Small datasets take a few seconds. Random forests on thousands of rows with many repeats can
take a minute or more in the browser.

## 5. Read the results — *Results*

- **Three condition cards**: the primary metric for baseline, corrupted and remediated
  (mean over runs, with standard deviation and median), and the difference from baseline.
- **Recovery**: how much of the corruption loss the remediation won back, with a status:
  *fully recovered*, *partially recovered*, *exceeded baseline*, *no recovery*, *remediation
  made it worse*, or — when there was nothing to recover — *corruption caused no loss* /
  *loss below measurable change* (no percentage is shown in those cases).
- **What corruption cost and what remediation won back**: the three values on one axis.
- **All metrics**: chart and table for every metric, with recovery per metric.
- **Per-run chart**: the primary metric in each run. If one run differs a lot from the others
  a warning appears, because the mean can then be misleading.
- **Classification detail**: confusion matrices, per-class F1 and recall, ROC curves (run 1).
  **Regression detail**: predicted vs actual and absolute-error quantiles.
- **Training data in each condition** and **Remediation statistics**: how many cells were
  injected or imputed, rows added or removed, class distributions.
- **Experiment configuration**: everything needed to reproduce the run, including library versions.

Use **JSON** to download the whole saved experiment. The page address contains the
experiment id, so it can be bookmarked or refreshed.

## 6. Statistics and SHAP — *Statistics & SHAP*

- **Research interpretation**: a short paragraph built from this experiment's numbers.
- **McNemar's test** (classification) or **Wilcoxon on paired errors** (regression), on the
  run-1 test rows, for baseline vs corrupted, corrupted vs remediated and baseline vs
  remediated, with Holm-adjusted p-values. When a test cannot be computed (for example no
  discordant pairs) the table says why.
- **Across repeated runs**: Wilcoxon signed-rank and paired t-test on the per-run values. With
  fewer than 6 runs Wilcoxon cannot reach p < 0.05; the page says so instead of showing a
  meaningless p-value. Use 7 or more runs if you want this test.
- **SHAP**: the method used for each model and its additivity error, mean |SHAP| per feature
  for the three models side by side, and a beeswarm per condition (each dot is one test row,
  coloured by the feature's value).

## 7. History and comparison

- **History** lists every experiment (completed and failed) with search and filters by issue,
  task, model and status. Tick two or more and press **Compare**. Delete one experiment or
  clear everything.
- **Compare** groups experiments by task type (classification scores are never ranked against
  regression errors), shows what varies between them, a metric chart and a recovery chart,
  a table, rankings, and pairwise McNemar / Wilcoxon tests where the experiments share the
  same test rows or seeds.

## 8. Good practice

- Compare remediation methods on the same dataset, split seed, severity and model (a study
  does this for you).
- Use several runs; look at the median and the per-run chart, not only the mean.
- A non-significant test means no difference was detected with this data, not that the
  methods are equivalent.
- Results describe this dataset and setting; they don't show that a method is best in general.
