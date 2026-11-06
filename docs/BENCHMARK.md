# Benchmark: how well do the data quality checks work?

This document measures `dq4ml.quality` (the checks behind `dq4ml check`, the scikit-learn gate and the
GitHub Action) on **public datasets with problems we inject ourselves**, so the right answer is known.
Every number below is computed by [`scripts/build_benchmark_doc.py`](../scripts/build_benchmark_doc.py) from
the CSV files in [`docs/results/quality/`](results/quality/), which are written by
[`scripts/quality_benchmark.py`](../scripts/quality_benchmark.py). Nothing was typed in by hand.

Reproduce everything (about 3 minutes on a 16-core machine):

```bash
pip install -e "backend[experiments]" joblib matplotlib
python scripts/quality_benchmark.py --out docs/results/quality --workers 6
python scripts/build_benchmark_doc.py
```

## 1. Method

**Datasets** (all public; sources and licences in `data/samples/README.md` and `data/benchmark/README.md`):

| dataset | source | task | rows | columns |
|---|---|---|---|---|
| adult_income | UCI Adult, 10,000-row sample | classification (income) | 10000 | 15 |
| breast_cancer | UCI Breast Cancer Wisconsin | classification (diagnosis) | 569 | 31 |
| wine_quality_red | UCI Wine Quality (red) | 6-class ordinal rating | 1599 | 12 |
| credit_g | OpenML 31, German Credit | classification (good/bad) | 1000 | 21 |
| pima_diabetes | OpenML 37, Pima Indians Diabetes | classification | 768 | 9 |
| california_housing | California Housing, 5,000-row sample | regression | 5000 | 9 |
| diabetes_progression | Diabetes progression (scikit-learn) | regression | 442 | 11 |

**Injection.** For each experiment we copy a dataset, apply one controlled corruption with a seeded random
generator (seeds [0, 1, 2, 3, 4]; 3 seeds for the cheaper-to-vary experiments, 15 for drift), and run the checks.
Where the dataset already contains natural duplicates we remove them first, so that the only duplicates left are the
injected ones. The checks never see which rows were injected.

**Metrics.** Precision, recall and F1 against the injected rows or cells; detection rates; and, for the score,
a rank correlation (Spearman) with the real loss of test accuracy.

**Software.** dq4ml 1.1.0, Python 3.11.6, numpy 2.4.6, pandas 3.1.0,
scikit-learn 1.9.1, scipy 1.17.1. Timing numbers were taken on a shared 16-core machine with other jobs running, so treat them as indicative.

## 2. False alarms on the untouched datasets

The same checks on the datasets exactly as downloaded. These datasets are **not** perfectly clean, so some findings
are real (e.g. the red-wine file really contains 240 repeated rows and the Adult file uses `?` for unknown values).

| dataset | score | grade |
|---|---|---|
| adult_income | 94.34 | B |
| breast_cancer | 95.34 | A |
| wine_quality_red | 69.24 | D |
| credit_g | 91.51 | B |
| pima_diabetes | 89.32 | B |
| california_housing | 98.79 | A |
| diabetes_progression | 100.00 | A |

Warnings and errors raised on them (notes are left out):

| dataset | check | column | severity | rows/cells | fraction |
|---|---|---|---|---|---|
| adult_income | class_balance | income | warning | 2410 | 24.1% |
| adult_income | label_errors | income | warning | 435 | 4.3% |
| adult_income | duplicates | (whole table) | warning | 4 | 0.0% |
| adult_income | disguised_missing | native_country | warning | 172 | 1.7% |
| adult_income | disguised_missing | occupation | warning | 578 | 5.8% |
| adult_income | disguised_missing | workclass | warning | 573 | 5.7% |
| wine_quality_red | class_balance | quality | error | 10 | 0.6% |
| wine_quality_red | duplicates | (whole table) | error | 240 | 15.0% |
| wine_quality_red | label_errors | quality | error | 396 | 24.8% |
| wine_quality_red | outliers | chlorides | warning | 32 | 2.0% |
| credit_g | label_errors | class | error | 191 | 19.1% |
| pima_diabetes | label_errors | class | error | 147 | 19.1% |
| pima_diabetes | outliers | (whole table) | warning | 45 | 5.9% |
| pima_diabetes | outliers | pres | warning | 35 | 4.6% |
| california_housing | outliers | AveBedrms | warning | 134 | 2.7% |

Reading this honestly: `label_errors` fires on every hard classification task (German credit, Pima, wine) because a
cross-validated model *disagrees* with a lot of labels that are not mistakes - the problems themselves are noisy.
The check measures disagreement, not ground-truth error; section 3 quantifies how much that matters.

## 3. Label errors (confident learning)

We flip a share of the labels to a different, randomly chosen class and ask which rows the check flags
(5 datasets x 5 seeds per rate). `confident_learning` is the shipped check ([Northcutt et al., 2021](https://arxiv.org/abs/1911.00068):
per-class confidence thresholds on cross-validated probabilities); `plain_disagreement` is the naive baseline that flags every row whose
cross-validated prediction differs from its label (same model, same folds).

| injected noise | method | precision | recall | f1 | flagged share of rows |
|---|---|---|---|---|---|
| 2% | confident_learning | 0.21 | 0.69 | 0.27 | 0.17 |
| 2% | plain_disagreement | 0.12 | 0.81 | 0.19 | 0.23 |
| 5% | confident_learning | 0.30 | 0.71 | 0.38 | 0.20 |
| 5% | plain_disagreement | 0.22 | 0.83 | 0.33 | 0.26 |
| 10% | confident_learning | 0.40 | 0.73 | 0.48 | 0.25 |
| 10% | plain_disagreement | 0.34 | 0.84 | 0.47 | 0.30 |
| 20% | confident_learning | 0.48 | 0.71 | 0.56 | 0.34 |
| 20% | plain_disagreement | 0.46 | 0.81 | 0.58 | 0.38 |

At 10% injected noise the F1 is 0.48 for confident learning against 0.47 for the plain baseline: confident learning gives up some recall for higher precision (largest gap at low noise), and the two are close from 10% upwards. Per dataset at 10% injected noise:

| dataset | precision @10% | recall @10% | F1 @10% | flagged share with 0% injected |
|---|---|---|---|---|
| adult_income | 0.51 | 0.69 | 0.59 | 0.04 |
| breast_cancer | 0.82 | 0.82 | 0.82 | 0.01 |
| credit_g | 0.23 | 0.62 | 0.33 | 0.19 |
| pima_diabetes | 0.24 | 0.70 | 0.36 | 0.19 |
| wine_quality_red | 0.18 | 0.85 | 0.30 | 0.37 |

The spread is the main finding. On an easy task (breast cancer) the check finds most injected flips with high precision. On the tasks where the flagged share is already high with no injected noise (German credit, Pima, wine - last column) most flagged rows are rows the model simply cannot explain,
so precision is low and the check works as a *ranking for review*, not as an automatic cleaner. The flagged share of rows with
**0%** injected noise is shown in the last column - read it as the dataset's baseline.

## 4. Exact duplicates

| injected copies | runs | reported count exactly right |
|---|---|---|
| 0% | 21 | 100% |
| 1% | 21 | 100% |
| 5% | 21 | 100% |
| 10% | 21 | 100% |
| 20% | 21 | 100% |

The reported count equals the number of injected copies in every run. (The report lists at most 200 row indices per
issue; the count is always exact.)

## 5. Disguised missing values

For 3 random columns per run we replace a share of cells with `-999` (numeric columns) or one of `?`, `N/A`, `unknown`, `-`, `null` (text columns) and check
whether the column is reported, and whether the reported count equals the injected count plus what was already there.

| cells replaced | columns tested | detected | exact_count |
|---|---|---|---|
| 1% | 63 | 81% | 76% |
| 5% | 63 | 81% | 76% |
| 10% | 63 | 81% | 76% |
| 20% | 63 | 83% | 78% |

Missed columns: adult_income.capital_gain, breast_cancer.area error, breast_cancer.mean area, breast_cancer.worst area, california_housing.AveOccup, california_housing.Population, credit_g.credit_amount, pima_diabetes.insu. In those columns the real values already span a wide range (for example Adult `capital_gain` runs from 0 to the legitimate top-code 99999), so `-999` is not far enough outside it: the rule requires a sentinel to lie more than two value-ranges beyond the other values, which is only possible when that range is below roughly 500, and it deliberately refuses to call `-999` in a wider column. That is a real limit of a statistical rule without domain knowledge, and the reason custom checks exist.

## 6. Outliers

One numeric column per run gets a share of values moved to mean +/- k standard deviations. The shipped check (3 IQR fences on a robustly scaled axis, log axis for skewed positive
columns) is compared with the textbook Tukey 1.5 IQR rule. "Flag rate on untouched values" counts values that were not injected but are flagged
(natural tail values, which a reviewer may or may not call errors).

| injected distance (sd) | method | precision | recall | flag rate on untouched values |
|---|---|---|---|---|
| 4 | dq4ml | 0.19 | 0.16 | 0.4% |
| 4 | tukey_1.5_iqr | 0.55 | 0.98 | 4.5% |
| 6 | dq4ml | 0.84 | 0.83 | 0.4% |
| 6 | tukey_1.5_iqr | 0.55 | 1.00 | 4.5% |
| 10 | dq4ml | 0.87 | 0.98 | 0.4% |
| 10 | tukey_1.5_iqr | 0.55 | 1.00 | 4.5% |

The textbook rule finds almost everything but also flags a large part of every natural distribution; the shipped rule is far more selective, at the cost of
missing moderate outliers (4 sd is inside its fences by design - a 4 sd value is not unusual in 10,000 rows of data).

## 7. Target leakage

We append a column derived from the label and ask whether `target_leakage` flags it (classification datasets, 3 seeds). The check reports a column when a one-column model
predicts the label with cross-validated skill >= 0.95 (warning) or >= 0.99 (error).

| variant | noise level | runs | detected |
|---|---|---|---|
| text copy of the label with a share of labels randomised | 0.00 | 15 | 100% |
| text copy of the label with a share of labels randomised | 0.02 | 15 | 93% |
| text copy of the label with a share of labels randomised | 0.10 | 15 | 0% |
| text copy of the label with a share of labels randomised | 0.30 | 15 | 0% |
| text copy of the label with a share of labels randomised | 0.50 | 15 | 0% |
| target code + gaussian noise (sd in class-code units) | 0.00 | 15 | 100% |
| target code + gaussian noise (sd in class-code units) | 0.05 | 15 | 100% |
| target code + gaussian noise (sd in class-code units) | 0.20 | 15 | 100% |
| target code + gaussian noise (sd in class-code units) | 0.50 | 15 | 0% |
| target code + gaussian noise (sd in class-code units) | 1.00 | 15 | 0% |

Across all these runs the check raised **0 false alarms on 2490 original columns** (a column per dataset and run, counted every time). By design it only catches
near-deterministic leaks: a copy of the label with 10% of its values randomised already falls below the 0.95 skill threshold and is *not* flagged.

## 8. Drift

Each dataset is split at random into a reference part (60%) and a new part (40%); one numeric column of the new part is shifted by a multiple of its standard deviation
(15 seeds x 7 datasets per shift; 0 = no shift, the false-alarm row).

| shift (sd) | runs | shifted column flagged | any drift warning | adversarial AUC | drift score |
|---|---|---|---|---|---|
| 0.00 | 105 | 0% | 0% | 0.49 | 100.00 |
| 0.10 | 105 | 51% | 51% | 0.64 | 62.12 |
| 0.25 | 105 | 77% | 80% | 0.69 | 49.94 |
| 0.50 | 105 | 97% | 100% | 0.78 | 12.50 |
| 1.00 | 105 | 100% | 100% | 0.89 | 0.00 |
| 2.00 | 105 | 100% | 100% | 0.97 | 0.00 |

With no shift the check raised no warning in any of the 105 random splits. A shift of half a standard deviation in one column of
one table is flagged in almost every run, and the adversarial AUC (can a classifier tell the new rows from the reference rows?) rises with the shift.

## 9. Does the score track the real accuracy loss?

For 4 classification datasets x 3 seeds we corrupt only the **training** part (label noise, minority under-sampling, 20% missing cells, outliers in 5 columns, 20% duplicated rows),
train a model, and measure balanced accuracy on the untouched test part. We compare the drop in the quality score (relative to the same dataset and seed without corruption) with the drop in accuracy of
a gradient-boosting model (a logistic regression is in the CSV too).

| corruption | level | mean score drop (points) | mean balanced-accuracy drop |
|---|---|---|---|
| duplicates | 0.2 | 7.307 | -0.000 |
| imbalance | 0.05 | 4.398 | 0.156 |
| imbalance | 0.1 | 3.721 | 0.117 |
| imbalance | 0.2 | 2.920 | 0.075 |
| imbalance | 0.5 | 0.071 | 0.005 |
| label_noise | 0.05 | 1.398 | 0.017 |
| label_noise | 0.1 | 3.292 | 0.019 |
| label_noise | 0.2 | 7.012 | 0.048 |
| label_noise | 0.3 | 11.587 | 0.120 |
| label_noise | 0.4 | 15.370 | 0.195 |
| missing | 0.2 | 17.588 | 0.005 |
| outliers | 0.05 | 7.266 | 0.001 |

Spearman rank correlation between the score drop and the accuracy drop:

| scope | Spearman rho |
|---|---|
| all runs | 0.25 |
| adult_income | 0.21 |
| breast_cancer | 0.49 |
| credit_g | 0.19 |
| pima_diabetes | 0.07 |

* **Label noise:** rho = 0.85 between score drop and accuracy drop (the score falls as the accuracy falls).
* **Imbalance:** the `balance` dimension alone has rho = 0.79; the overall score has rho = 0.48 because the other dimensions barely react to it.
* **All corruptions pooled:** rho = 0.25 (logistic regression: 0.20). The pooled number is low because several corruptions lower the score without hurting these models:
  20% missing cells costs the score a lot but the gradient-boosting model reads NaN natively, duplicates and outliers barely move test accuracy. The score says "this data has a problem", not "this model will lose accuracy".

## 10. Runtime

Synthetic data from `sklearn.datasets.make_classification` (timing only; 20 features + a binary target).

| rows | fast (no model-based checks) | full |
|---|---|---|
| 1,000 | 0.03 | 0.77 |
| 10,000 | 0.07 | 1.99 |
| 100,000 | 0.53 | 2.82 |
| 200,000 | 1.12 | 3.46 |
| 50,000 | 0.27 | 2.55 |

Model-based checks look at a seeded sample of at most 20,000 rows (label errors) or 10,000 rows (leakage), which is why the full run grows slowly beyond that size. The row-level
results for larger tables therefore describe the sample.

## 11. What changed after the first run (and why the numbers are not pure hold-out)

The checks were developed on these same datasets, not on separate ones, so **every number above is in-sample for the design choices**. We kept the first run's
output in [`docs/results/quality-first-run/`](results/quality-first-run/) so the changes can be audited. After reading it we changed:

1. `disguised_missing`: the strings `none`, `unknown`, `nil`, `missing`, `undefined` became *notes without a score penalty* (the first run flagged the real category `none` in German credit
   as a placeholder). Numeric placeholders no longer need more than 10 distinct values but must lie far outside the other values' range.
2. `target_leakage`: smaller leaf size for the one-column tree. In the first run an exact copy of the label was found in only 80% of the numeric-copy runs (it failed on the 6-class wine target whose rarest class has 10 rows); now see section 7.
3. `label_errors` score penalty: reaches 0 at 50% flagged rows instead of 20%, because the first run saturated on hard datasets and could not tell 20% from 40% label noise.
4. `drift`: the score now also reacts to the number of shifted columns when the (slower) adversarial check is skipped in fast mode. Also the benchmark now removes natural duplicates before splitting:
   in the first run 29% of the no-shift splits raised a warning, all because identical rows landed on both sides (which the check correctly reports as contamination).
5. `outliers`: fences were widened (3 IQR, log axis for skewed positive columns, mode excluded for zero-inflated columns) after the Adult and Breast Cancer datasets showed that the textbook 1.5 IQR rule flags a large part of natural tails.

Overall scores before and after those changes (untouched datasets):

| dataset | first run | final |
|---|---|---|
| adult_income | 91.44 | 94.34 |
| breast_cancer | 94.52 | 95.34 |
| wine_quality_red | 58.03 | 69.24 |
| credit_g | 68.97 | 91.51 |
| pima_diabetes | 76.56 | 89.32 |
| california_housing | 98.79 | 98.79 |
| diabetes_progression | 100.00 | 100.00 |

The pooled score-vs-accuracy correlation moved from -0.00 (first run) to 0.25.

## 12. Limitations

* Only tabular data, mostly classification; the two regression datasets are used for the non-label checks only.
* Seven public datasets of 442 to 10,000 rows. Larger or messier tables (free text, dates, hierarchical keys) were not benchmarked.
* The injected problems are synthetic and independent (random flips, random placeholders). Real label noise is usually class-dependent, and real missingness is rarely random.
* Label-error flags are *candidates* for review: at 10% injected noise precision is 0.18 to 0.24 on German credit, Pima and wine (section 3).
* The score is a heuristic triage signal with documented weights (`dq4ml/quality/scoring.py`); it is not calibrated to any particular model's accuracy (section 9).
* The thresholds were set by the author while looking at these datasets (section 11). A fair out-of-sample estimate needs other datasets.
* Timings come from one shared machine.
