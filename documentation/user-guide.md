# DQ4ML-Core User Guide

## Controlled Experiments (7-Step Guided Workflow)

Open the home page (**Controlled Experiments**) and follow the 7 numbered steps:

### Step 1 — Upload Dataset
- Click **Upload CSV** to load any clean tabular classification CSV from your computer, **or** click a built-in dataset such as **Breast Cancer Wisconsin (569 rows)** (~5 seconds for a full 5-model study) or **Adult Income (10,000 rows)**.
- Confirm the **Classification Target Column** (binary or multiclass).

### Step 2 — Select Data Quality Issue
Pick one of the four paper-evaluated tabular issues:
1. **Missing Values** — randomly blanks out training feature cells (MCAR).
2. **Outliers** — injects extreme numerical anomalies (`mean ± 5σ`) into training numeric columns.
3. **Duplicate Records** — replicates sampled training rows (70% exact + 30% slight-jitter near-duplicates).
4. **Mislabeled Data** — flips target class labels on selected training rows (test labels remain untouched).

### Step 3 — Select Severity
- Choose **Low (5%)**, **Medium (10%)**, or **High (20%)**.
- Optionally tick **Include Low / Medium / High Severity Curve (Paper Table VI)** to plot degradation and remediation across all three levels.

### Step 4 — Apply Remediation (Strategy 1 vs Strategy 2)
The paper's canonical Strategy 1 (baseline) and Strategy 2 (advanced) are pre-selected automatically for your chosen issue:
- **Missing Values:** Median/Mode Imputation vs KNN Imputation
- **Outliers:** IQR Capping vs Isolation Forest Treatment
- **Duplicate Records:** Exact Duplicate Removal vs Near-Duplicate & Conflict Consolidation
- **Mislabeled Data:** Out-of-Fold Confidence Filtering vs Cross-Validated Label Correction

Both strategies are fitted strictly on the degraded training partition (zero test leakage). You may also swap either dropdown to test alternative catalog methods.

### Step 5 — Run Models
All **5 classification models** from the paper are enabled by default:
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

Adjust repeated stratified splits (default **5 repeats** for paired statistical power), test split ratio (default **20%**), primary metric (default **F1-score**), and random seed (default **42**), then click **Run Controlled Experiment**.

### Step 6 — Compare Results
Inspect:
- **KPI Summary Cards:** Clean Baseline, Degraded Drop, Strategy 1, and Strategy 2 (with BEST badge & recovery %).
- **Data-Driven Remediation Recommendation:** Plain-English verdict with p-value significance badge (`α = 0.05`) plus most sensitive and most resilient models.
- **Cross-Model Grouped Bar Chart:** Switch live between Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- **Aggregate Table (Tables II–V)** & **Per-Model Breakdown Table (Table VII)**.
- **Statistical Significance Panel (Table VIII, α = 0.05):** Paired t-test & Wilcoxon signed-rank p-values, mean differences, and 95% confidence intervals.

### Step 7 — Download Results
Export verified outputs with one click:
- **Download Metrics CSV** — clean spreadsheet of aggregate and per-model metrics across all 4 conditions.
- **Research Summary (.md)** — formatted Markdown report with tables and recommendation.
- **Full JSON** — complete reproducible experiment record.

---

## Quality Checks (Supporting Pre-Training Feature)

Open **Quality Checks** in the top navigation bar to audit an existing dataset *before* training:
1. Pick an uploaded dataset or click a one-click sample audit.
2. Optionally choose the target column (enables label-quality and target-leakage checks).
3. Click **Run Quality Checks** to inspect the 0–100 score, A–F grade, dimension bars, and filterable findings (`error` / `warning` / `info`), and download JSON or Markdown reports.

## Experiment History

Open **History** to search, filter by issue/model/status, reopen any past Controlled Experiment or single-model run, or delete old records.
