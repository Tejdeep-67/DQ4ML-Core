# Data quality checks: user guide

`dq4ml.quality` looks at a table (and optionally its target column and a reference table) and answers
**what is wrong with this data before a model trains on it**. It needs only numpy, pandas, scipy and scikit-learn.

```python
import pandas as pd
from dq4ml.quality import analyze

df = pd.read_csv("loans.csv")
report = analyze(df, target="default")        # runs every applicable check
report.score, report.grade                    # 87.4, "B"
print(report.to_markdown())
report.save("report.html")                    # self-contained dashboard page (also .json, .md)
```

## Checks

| Check | Dimension | Needs | What it finds |
|---|---|---|---|
| `missing_values` | completeness | | empty cells per column and row; empty target; mostly-empty rows |
| `disguised_missing` | completeness | | `?`, `N/A`, `null`, `-` ... (and `-999`, `9999` that sit far outside the other values); `none`/`unknown` are only notes because they are often real categories |
| `duplicates` | uniqueness | | repeated rows; identical features with different labels |
| `constant_columns` | validity | | constant / near-constant columns, identifier-like columns, very high-cardinality text |
| `mixed_types` | validity | | numbers stored as text, columns that mix numbers and words |
| `inconsistent_categories` | validity | | `Male` / `male ` / `MALE` |
| `outliers` | validity | | values beyond 3 (robustly scaled) IQR; log axis for skewed positive columns; mode excluded for zero-inflated columns |
| `redundant_features` | validity | | numeric pairs with abs(r) >= 0.98 |
| `class_balance` | balance | target | majority/minority ratio, classes with fewer than 10 rows; skewed numeric target |
| `sample_size` | balance | | fewer than 100 rows, fewer than 10 rows per column |
| `label_errors` | label_quality | target, classification | rows whose label a 5-fold cross-validated model confidently disagrees with (confident learning, Northcutt et al. 2021) |
| `target_leakage` | leakage | target | one column that alone predicts the target with cross-validated skill >= 0.95 |
| `drift` | drift | reference | per-column KS / chi-square + PSI, adversarial validation (can a classifier tell new from reference?), rows that appear in both tables |

`dq4ml list-checks` prints the same list for the installed version (plugins included).

Each issue carries a **severity** (`info`, `warning`, `error`), the **column**, the exact **count** and **fraction** of affected rows or cells,
up to 200 **row indices**, and a `details` dictionary with the numbers behind it.

## The score

Each issue has a penalty between 0 and 1 chosen by its check. A dimension scores `100 * (1 - min(1, sum of penalties))`;
the overall score is the weighted mean of the dimensions that were *evaluated* (no target means no `label_quality`, no reference means no `drift`; those are
shown as "-" and are not counted as perfect). Weights and every penalty formula are in
[`scoring.py`](../backend/dq4ml/quality/scoring.py) and the check functions. The score is a triage signal for comparing a dataset with its earlier self.
It is **not** calibrated across datasets (a hard dataset with honest noisy labels scores lower than an easy one) and it does not predict accuracy loss;
[BENCHMARK.md](BENCHMARK.md) measures how well it tracks that.

## Command line

```bash
dq4ml check data.csv --target label --format json,md,html --out dq4ml-report
dq4ml check test.csv --reference train.csv --target label          # drift + train/test overlap
dq4ml check data.csv -t label --fail-under 80 --fail-on error       # exit status 1 when the gate fails
dq4ml check data.csv --fast                                         # skip the model-based checks
dq4ml check data.csv --plugin my_checks.py --skip redundant_features
dq4ml compare before/report.json after/report.json --max-drop 2     # regression gate between two runs
dq4ml render a.json b.json -o both.html                             # several reports in one dashboard
dq4ml list-checks
```

Exit status: 0 passed, 1 quality gate failed, 2 could not run (bad file, bad column, broken plugin). Reads CSV/TSV (encoding and delimiter detected),
JSON lines and Parquet (with `pyarrow`). A `dq4ml.toml` in the working directory is read automatically ([example](examples/dq4ml.toml)).

## scikit-learn

```python
from sklearn.pipeline import make_pipeline
from dq4ml.quality.sklearn import DataQualityGate

pipe = make_pipeline(DataQualityGate(fail_under=70, fail_on="error", on_fail="raise"), preprocessing, model)
pipe.fit(X_train, y_train)      # raises DataQualityError (with .report) if the training data fails the gate
pipe.predict(X_new)             # warns or raises if X_new has drifted away from X_train
```

The gate never changes the data (`transform` returns its input), is clone- and cross-validation-safe, and keeps `report_` after fitting.

## pandas

```python
import dq4ml.quality                      # registers the accessor
df.dq.check(target="label")               # -> Report
df.dq.report("report.html", target="label")
test_df.dq.drift(train_df)
```

## Dashboard

* `report.save("x.html")` / `--format html` writes one self-contained HTML file (no network requests, works offline).
* The same page is hosted at **/dashboard/** of the DQ4ML site: drop one or more `report.json` files on it, switch between them, compare two runs,
  and see the score history kept in your browser. Reports are read locally and never uploaded.

## Reading label-error output

`label_errors` lists rows ranked by how strongly the model prefers another label. The share is an **upper bound** on label noise on tasks where the model
itself is not very accurate (see BENCHMARK.md section 3). Review the top-ranked rows first.
