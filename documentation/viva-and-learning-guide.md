# DQ4ML-Core — Complete Project Learning & Viva Guide

**Project Title:** Evaluating Data Quality Remediation for Machine Learning on Tabular Data (`DQ4ML-Core`)
**Authors:** Mannava Lohith Surya, Swathi Nelavalli, Karnati Jagadeesh Kumar, Kellampalli Tejdeep
**Department:** Computer Science & Engineering (Data Science), RVR & JC College of Engineering, Guntur
**Repository:** `https://github.com/Tejdeep-67/DQ4ML-Core`

---

## 1. How to Explain This Project in 30 Seconds (Viva Opening)

> *"In machine learning, people usually apply data cleaning like mean imputation or dropping duplicates by habit—without measuring whether that cleaning actually helps the downstream ML model. **DQ4ML-Core** turns data quality remediation into a controlled, reproducible scientific experiment. Given any clean tabular dataset, it splits train and test first so the test set is never touched, injects four real-world data quality issues—missing values, outliers, duplicate records, and mislabeled data—at Low (5%), Medium (10%), and High (20%) severities strictly into the training split, applies two competing remediation strategies side-by-side, trains five classification algorithms—Logistic Regression, Decision Tree, Random Forest, SVM, and XGBoost—evaluates all five metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC), and runs paired statistical significance tests at α = 0.05 to recommend the winning strategy."*

---

## 2. System Architecture (End-to-End)

DQ4ML-Core uses a **Single-Engine, Dual-Runtime Architecture**: the exact same Python package (`backend/dq4ml/`) runs both on a native FastAPI server and inside the user's browser via Pyodide WebAssembly.

### Four Architectural Layers

1. **Presentation Layer (`frontend/src/` — React 19, TypeScript, Tailwind CSS v4, Recharts):**
   - **Controlled Experiments (`/`):** Centerpiece 7-step guided workbench (`Upload Dataset → Select Data Issue → Select Severity → Apply Remediation → Run Models → Compare Results → Download Results`).
   - **Quality Checks (`/quality`):** Clearly separated supporting pre-training audit powered live by `dq4ml.quality.analyze` (0–100 score, A–F grade, dimension bars, findings table).
   - **History (`/history`) & Results (`/experiments/:id`):** Searchable, persistent experiment archive with one-click reopen, delete, and CSV/Markdown/JSON export.
   - **Paper & Guide (`/methodology`):** Equations, 4×2 strategy matrix, 5 models, statistical rules, and honest runtime disclosure.
2. **Engine Transport Layer (`frontend/src/engine/`):**
   - Switches cleanly via `VITE_ENGINE`:
     - `server` (`http.ts`): HTTP JSON requests to FastAPI (`uvicorn app.main:app`) scoped per browser via `X-Workspace-Id`.
     - `browser` (`browser.ts` + `worker.ts`): Web Worker RPC calling `dq4ml.rpc.Rpc` inside Pyodide 0.29.5 WebAssembly (`scikit-learn 1.7.0`, `xgboost 2.1.4`, `pandas 2.3.3`, `scipy 1.14.1`).
3. **Core Scientific Engine (`backend/dq4ml/`):**
   - `paper_study.py`: Orchestrates the 4-condition (`Clean`, `Degraded`, `Strategy 1`, `Strategy 2`) × 5-model × R-repeat paper protocol, recovery math, statistical tests, severity sweeps, and recommendation engine.
   - `corruption.py`: Deterministic, seeded, train-only corruption generators (`inject_missing`, `inject_outliers`, `inject_duplicates`, `inject_mislabeled`).
   - `remediation.py`: Leak-free, train-only remediation methods (`median`, `knn`, `iqr_cap`, `iso_forest`, `exact_dedup`, `near_dedup`, `conf_filter`, `model_relabel`).
   - `models.py`: Five classification models (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `SVC`, and `XGBLabelWrapper` over real `xgboost.XGBClassifier`), each wrapped inside a `sklearn.pipeline.Pipeline` with `StandardScaler` / `OneHotEncoder`.
   - `metrics.py` & `recovery.py`: Computes Accuracy, Precision, Recall, F1-score, ROC-AUC (binary and macro-averaged multiclass), and guarded Recovery %.
   - `stats.py`: Paired t-test, Wilcoxon signed-rank test, Shapiro-Wilk normality test, McNemar's test, and Holm-Bonferroni correction at `α = 0.05`.
   - `quality/`: Pluggable pre-training audit checks, weighted 0–100 scoring, CLI (`dq4ml check`), `DataQualityGate` for sklearn, and HTML/Markdown/JSON reports.
4. **Persistence Layer (`backend/dq4ml/store.py` — SQLAlchemy + SQLite):**
   - Stores dataset metadata (`datasets` table; raw CSV bytes saved once on disk with SHA-256 integrity hash) and experiment records (`experiments` table; config, summary scores, full JSON results).

---

## 3. Research Paper Methodology & Formal Equations

The system implements Sections III & IV of the paper verbatim:

- **Eq. (1) — Clean Reference Dataset:**
  > `D_clean = {(x_i, y_i) | i = 1 ... N}`
  where `x_i` is the feature vector, `y_i` is the target class, and `N` is the number of rows.
- **Eq. (2) — Controlled Degradation:**
  > `D_degraded = G(D_clean_train, Q, S)`
  where `Q ∈ {Missing Values, Outliers, Duplicate Records, Mislabeled Data}` and `G` operates **strictly on a copy of the training partition**.
- **Eq. (3) — Severity Controller:**
  > `S ∈ {Low (5%), Medium (10%), High (20%)}`
- **Eq. (4) — Data Remediation:**
  > `D_remediated = R(D_degraded, M)`
  evaluated for two competing strategies `M_1` (Strategy 1) and `M_2` (Strategy 2), both fitted strictly on `D_degraded`.
- **Eq. (5) — Model Training & Prediction:**
  > `ŷ = f_θ(D)`
  for identical algorithm class, hyperparameters, and random seed across all four conditions (`Clean`, `Degraded`, `Strategy 1`, `Strategy 2`), tested on the **exact same untouched clean test set** `D_clean_test`.
- **Eqs. (6)–(9) — Classification Metrics:**
  - **Accuracy** = `(TP + TN) / (TP + TN + FP + FN)`
  - **Precision** = `TP / (TP + FP)`
  - **Recall** = `TP / (TP + FN)`
  - **F1-score** = `2 × (Precision × Recall) / (Precision + Recall)`
  - **ROC-AUC:** Area under the Receiver Operating Characteristic curve (class probabilities for LR/DT/RF/XGBoost; decision function for SVM; One-vs-Rest macro average for multiclass).
- **Recovery Percentage:**
  > `Recovery % = [(Score_remediated − Score_degraded) / (Score_clean − Score_degraded)] × 100%`
  Guarded so it is only reported when degradation exceeds the minimum measurable single-row change (`1 / N_test`).

---

## 4. The Four Data Quality Issues & Three Severities

| Issue (`Q`) | Low (5%) | Medium (10%) | High (20%) | Exact Injection Mechanism (`corruption.py`) | Why It Hurts ML Models |
|---|---|---|---|---|---|
| **Missing Values** | 5% cells | 10% cells | 20% cells | MCAR random removal of feature cells (never empties an entire column); untreated condition uses naive placeholder (`0.0` / `"__missing__"`). | Distorts feature means/variances and shifts linear/distance boundaries toward artificial zero spikes. |
| **Outliers** | 5% rows/col | 10% rows/col | 20% rows/col | Numeric values perturbed to `mean ± 5 × std` (`extreme` mode) on training rows only. | Explodes `StandardScaler` variance, pulls Logistic Regression weights & SVM hyperplanes, and wastes tree split thresholds. |
| **Duplicate Records** | +5% rows | +10% rows | +20% rows | Replicates observations from a concentrated training pool (70% exact clones + 30% slight 1.5%σ measurement-jitter near-duplicates), then shuffles. | Implicitly up-weights duplicated rows, biasing empirical risk minimization and overfitting decision trees / boosting rounds. |
| **Mislabeled Data** | 5% labels | 10% labels | 20% labels | Randomly flips training target labels `y_i` to a different valid class (preserving ≥ 2 rows per class; test labels never touched). | Directly corrupts the supervision signal, causing models (especially unpruned trees & boosting) to memorize contradictory boundaries. |

---

## 5. The Eight Remediation Strategies (Strategy 1 vs Strategy 2)

Every strategy is fitted **exclusively on the degraded training partition**:

### 1. Missing Values (`missing`)
- **Strategy 1 — Median / Mode Statistical Imputation (`median`):** Fills numeric NaNs with the training column median and categorical NaNs with the training mode. Fast, univariate, ignores cross-feature correlations.
- **Strategy 2 — KNN Imputation (`knn`, `k=5`):** Standardizes numeric features and one-hot encodes categoricals on the degraded training set, finds the 5 nearest neighbors in feature space, and imputes missing entries using neighbor averages. **Why S2 usually wins:** Preserves multivariate correlations between features (e.g., cell radius & perimeter in Breast Cancer).

### 2. Outliers (`outliers`)
- **Strategy 1 — IQR Capping / Winsorisation (`iqr_cap`):** Computes training quartiles `Q1, Q3` and `IQR = Q3 − Q1`, clipping out-of-range values to `[Q1 − 1.5×IQR, Q3 + 1.5×IQR]`. **Limitation:** Piles corrupted rows right onto the boundary fences rather than restoring true central values.
- **Strategy 2 — Isolation Forest Detection & Inlier Median Restoration (`iso_forest`):** Fits a multivariate `IsolationForest` (`n_estimators=100`) on standardized training features, separates inliers from anomalies, computes clean inlier medians and fences, and restores anomalous extreme values to the inlier median. **Why S2 usually wins:** Detects multivariate anomalies and removes boundary-fence pile-up without discarding training rows.

### 3. Duplicate Records (`duplicates`)
- **Strategy 1 — Exact Duplicate Removal (`exact_dedup`):** Drops identical `(X, y)` rows in the training split (`keep="first"`). Removes exact clones completely, but misses slight-jitter near-duplicates.
- **Strategy 2 — Near-Duplicate & Conflict Consolidation (`near_dedup`):** Removes exact duplicates first, then builds a standardized feature space (`StandardScaler` + `OneHotEncoder`), clusters observations within a dimension-normalized Euclidean radius via `NearestNeighbors` + Union-Find, keeps each cluster's medoid record, and resolves any label conflicts by majority vote. **Why S1 vs S2 is often close (matching Paper Table VIII):** Exact duplicates account for most of the distortion, so S2 gives a modest extra gain on near-duplicates that may not always cross `p < 0.05`.

### 4. Mislabeled Data (`mislabeled`)
- **Strategy 1 — Out-of-Fold Confidence Filtering (`conf_filter`):** Runs leak-free Stratified K-Fold cross-validation *inside the degraded training set* using a soft-voting ensemble (Logistic Regression + Random Forest). Computes out-of-fold probability `P_OOF(y_given | x_i)` and removes rows where the given label has probability `< 0.30` and disagrees with the ensemble prediction (capped safely at `max_drop_fraction = 0.35`). **Trade-off:** Cleans noise but shrinks training sample size.
- **Strategy 2 — Cross-Validated Label Correction (`model_relabel`):** Uses the same leak-free out-of-fold ensemble inside the degraded training set, but instead of deleting noisy rows, **relabels** rows where `max P_OOF ≥ 0.65` and `argmax P_OOF ≠ y_given`. **Why S2 usually wins:** Corrects flipped labels while preserving 100% of the training sample size!

---

## 6. The Five Machine Learning Algorithms (`models.py`)

| Algorithm | Model Family | Scaling Needed? | How It Works | Sensitivity to Data Quality |
|---|---|---|---|---|
| **Logistic Regression** | Linear | Yes (`StandardScaler`) | Maximizes log-likelihood of a linear decision boundary `P(y=1 | x) = σ(wᵀx + b)` with L2 regularization (`C = 1.0`). | Very sensitive to **missing placeholder zeros** and **extreme outliers** (which distort mean/std scaling and weights); fairly resilient to mild label noise because linear boundaries cannot memorize scattered flips. |
| **Decision Tree** | Single Tree (CART) | No | Recursively splits features to minimize Gini impurity. | Resilient to monotonic feature outliers, but **highly sensitive to mislabeled data** (deep leaves memorize flipped labels) and duplicate over-weighting. |
| **Random Forest** | Bagging Ensemble | No | Trains 100 bootstrap Decision Trees with random feature subsets and averages class probabilities. | Strong natural resilience to random missingness and mild noise thanks to bootstrap averaging; still degrades markedly under high label noise without remediation. |
| **Support Vector Machine (SVM)** | Kernel Margin (RBF) | Yes (`StandardScaler`) | Finds the maximum-margin hyperplane in RBF kernel space separating classes. | **Highly sensitive to outliers** (distorts scaling and support vectors) and missing placeholders; very robust to mild label noise due to soft margin `C = 1.0`. |
| **XGBoost** | Gradient Boosted Trees | No | Sequentially fits depth-4 regression trees (`xgboost.XGBClassifier`, `tree_method="hist"`, `lr=0.1`, 100 trees) to negative gradients of log-loss. | Highest clean baseline accuracy on tabular data, but **sensitive to mislabeled data** because boosting focuses later trees on hard-to-classify (mislabeled!) training points. |

*Engineering detail for viva:* `xgboost.XGBClassifier` requires integer class labels `0..K-1`, whereas scikit-learn classifiers accept string labels directly. `DQ4ML-Core` wraps `XGBClassifier` in `XGBLabelWrapper(BaseEstimator, ClassifierMixin)` using `LabelEncoder` internally so XGBoost works seamlessly with arbitrary string classes (binary or multiclass) inside `sklearn.pipeline.Pipeline` in both CPython and Pyodide WASM.

---

## 7. Statistical Significance Testing (α = 0.05)

Why do we run statistical tests instead of just comparing two averages? Because on a single train/test split, Strategy 2 beating Strategy 1 by `+0.5%` could simply be random split luck.

- **Paired Design:** Across `R` repeated stratified splits (default `R = 5`) and `M` models (default `M = 5`), each observation pair `(a_(m,r), b_(m,r))` compares two conditions on the **exact same model, same random seed, and byte-identical test rows** (`n = M × R = 25` aligned pairs).
- **Paired t-test (`scipy.stats.ttest_rel`):** Tests whether the mean difference `d̄ = (1/n) Σ(b_i − a_i)` differs significantly from zero, alongside a 95% t-confidence interval.
- **Shapiro-Wilk Normality Test (`scipy.stats.shapiro`):** Checks whether the paired differences `d_i` are approximately normal.
- **Wilcoxon Signed-Rank Test (`scipy.stats.wilcoxon`):** Non-parametric paired alternative used automatically as the primary p-value whenever Shapiro-Wilk rejects normality (`p_Shapiro < 0.05`) and `n ≥ 6`.
- **Decision Rule (`α = 0.05`):**
  - If `p < 0.05`: Reject `H₀` — statistically significant performance difference between strategies.
  - If `p ≥ 0.05`: Fail to reject `H₀` — observed difference may be due to sampling variation (does *not* prove equality).

---

## 8. Verified Experimental Results (Breast Cancer Wisconsin — 5 Models × 5 Repeats, High 20% Severity)

Real numbers computed by `DQ4ML-Core` (`backend/dq4ml/paper_study.py`, `breast_cancer_wisconsin.csv`, 569 rows, 20% clean test split = 114 rows, 100 real model fits per issue):

| DQ Problem (High 20%) | Clean F1 | Degraded F1 | Strategy 1 F1 | Strategy 2 F1 | S2 Recovery | S1 vs S2 p-value |
|---|---:|---:|---:|---:|---:|---:|
| **Missing Values** (Median vs KNN) | 94.41% | 89.60% | 93.38% | **94.18%** | **95.2%** | 0.0813 |
| **Outliers** (IQR Cap vs Isolation Forest) | 94.41% | 90.76% | 91.32% | **93.60%** | **77.7%** | **0.0005 (Sig.)** |
| **Duplicate Records** (Exact vs Near-Dedup) | 94.41% | 94.24% | 94.40% | **94.51%** | Full | 0.7531 |
| **Mislabeled Data** (Conf. Filter vs Relabel) | 94.41% | 86.47% | 91.28% | **92.36%** | **74.2%** | 0.1615 |

Notice how the empirical trends mirror the research paper cleanly:
1. All four issues degrade ML performance relative to Clean (Mislabeled Data and Missing Values hurt hardest).
2. Strategy 2 consistently achieves the highest recovery across all four issues.
3. Duplicate remediation strategies show the smallest gap between S1 and S2 (non-significant, matching Paper Table VIII).
4. Different algorithms respond differently (e.g., Logistic Regression & SVM are most sensitive to Missing/Outliers, while Decision Tree & XGBoost are most sensitive to Mislabeled Data).

---

## 9. 30 Likely Viva Examiner Questions & Crisp Model Answers

1. **Q: What problem does DQ4ML-Core solve?**
   **A:** It evaluates data quality remediation empirically on downstream ML performance rather than treating data cleaning as guesswork. It measures exact degradation and recovery across 4 issues, 3 severities, 8 remediation strategies, and 5 ML algorithms with statistical significance testing.
2. **Q: Why did you choose these exact four data quality issues?**
   **A:** Missing values, outliers, duplicate records, and mislabeled data represent the four primary tabular data defects across completeness, validity, uniqueness, and label accuracy—directly matching our research paper and benchmark literature (CleanML, JENGA, Mohammed et al. 2025).
3. **Q: How do you guarantee there is zero data leakage from the test set?**
   **A:** We perform the stratified train/test split *first*. Corruption, imputation, outlier fences, deduplication, out-of-fold label cleaning, `StandardScaler`, and `OneHotEncoder` are fitted **strictly on the training partition**. We snapshot `(X_test, y_test)`, store its SHA-256 row-index fingerprint, and run `assert test_snapshot.equals(X_test)` after every repeat.
4. **Q: Why do you evaluate Clean, Degraded, Strategy 1, and Strategy 2 on the same test split?**
   **A:** Holding the test set fixed eliminates test-sampling variance, enabling valid **paired** comparisons where any metric change comes strictly from training-set quality and remediation.
5. **Q: Why use F1-score and ROC-AUC in addition to Accuracy?**
   **A:** Accuracy can be misleading on imbalanced datasets (a trivial majority-class predictor can score 85% accuracy with 0% recall). F1 balances Precision and Recall, while ROC-AUC evaluates threshold-independent class ranking.
6. **Q: How does your system handle multiclass datasets?**
   **A:** Precision, Recall, and F1 use macro averaging across all classes; ROC-AUC uses One-vs-Rest macro averaging; `inject_mislabeled` flips each selected label to another valid class; and `XGBLabelWrapper` switches automatically from `binary:logistic` to `multi:softprob`.
7. **Q: Why does KNN Imputation (Strategy 2) generally outperform Median Imputation (Strategy 1)?**
   **A:** Median imputation treats each column independently and collapses variance toward one constant. KNN imputation leverages correlations with other features in standardized space to reconstruct realistic values.
8. **Q: Why does Isolation Forest (Strategy 2) beat IQR Capping (Strategy 1) on extreme outliers?**
   **A:** IQR capping clips outliers onto the fence boundaries (`Q3 + 1.5·IQR`), leaving clusters of distorted points at the edges that still pull linear/SVM margins. Isolation Forest isolates anomalies multivariately and restores their extreme coordinates to clean inlier medians.
9. **Q: What is the difference between Exact Duplicate Removal (S1) and Near-Duplicate Consolidation (S2)?**
   **A:** S1 drops only byte-identical `(X, y)` duplicates. S2 removes exact duplicates *and* clusters near-identical feature vectors within a dimension-normalized standardized Euclidean radius using NearestNeighbors + Union-Find, keeping the cluster medoid with majority-vote label consensus.
10. **Q: Why didn't Duplicates S1 vs S2 reach statistical significance (p ≥ 0.05) in the paper and in our runs?**
    **A:** Because exact clones cause the majority of duplicate-induced over-weighting, so S1 already recovers most of the lost performance; S2's incremental gain on near-duplicates is smaller and often stays within sampling variance at α = 0.05.
11. **Q: How does Cross-Validated Label Correction (S2) work without leaking test labels?**
    **A:** It runs Stratified K-Fold cross-validation **entirely inside the degraded training split** using a Logistic Regression + Random Forest ensemble to compute out-of-fold probabilities. Test rows are never seen.
12. **Q: Why does Model Relabeling (S2) outperform Confidence Filtering (S1) on mislabeled data?**
    **A:** S1 deletes suspected mislabeled rows, shrinking the training set (up to 20–35% fewer samples at High severity). S2 fixes high-confidence flipped labels in place, keeping 100% of the training data.
13. **Q: Why did you include XGBoost alongside Logistic Regression, Decision Tree, Random Forest, and SVM?**
    **A:** The five models span five distinct inductive biases: linear (LR), single axis-aligned tree (DT), bagged trees (RF), kernel max-margin (SVM), and gradient-boosted trees (XGBoost)—directly matching our paper's five algorithms.
14. **Q: Which model is most sensitive to mislabeled data and why?**
    **A:** Decision Trees (unpruned leaves memorize flipped points) and XGBoost (sequential boosting assigns larger gradients/weights to misclassified—i.e., mislabeled—rows).
15. **Q: Which models are most sensitive to outliers and why?**
    **A:** Logistic Regression and SVM, because extreme outliers inflate `StandardScaler` variance and skew distance/dot-product margins, whereas tree splits depend only on rank order.
16. **Q: Why do you run both Paired t-test and Wilcoxon Signed-Rank test?**
    **A:** Paired t-test has maximum statistical power when paired differences are normally distributed; Wilcoxon signed-rank is distribution-free and reliable when Shapiro-Wilk detects non-normality.
17. **Q: What does α = 0.05 mean in plain English?**
    **A:** A 5% significance threshold—we only declare a strategy difference statistically significant if the probability of observing a difference at least that large by chance under the null hypothesis is below 5%.
18. **Q: What does a p-value > 0.05 mean? Does it prove S1 and S2 are equal?**
    **A:** No—it means we lack sufficient statistical evidence to reject the null hypothesis of no difference on these runs; it does *not* prove exact equivalence.
19. **Q: How is Recovery % defined, and when is it guarded?**
    **A:** `Recovery = [(R − D) / (C − D)] × 100%`. If degradation `(C − D)` is smaller than one test row's effect (`1 / N_test`), dividing by near-zero noise would explode the percentage, so we mark recovery as `below_noise` instead of showing a misleading number.
20. **Q: How does the app run real Python, scikit-learn, and XGBoost on Netlify without a backend server?**
    **A:** Netlify serves a static React bundle plus **Pyodide 0.29.5 WebAssembly** wheels (`numpy`, `pandas`, `scipy`, `scikit-learn 1.7.0`, **`xgboost 2.1.4`**) and our exact `backend/dq4ml/` package zipped as `dq4ml.zip`. A Web Worker executes real Python locally inside the visitor's browser, persisting SQLite to browser IndexedDB.
21. **Q: Is a cloud backend or cloud database deployed on Netlify?**
    **A:** No—and we state this transparently in the UI badge and documentation. On Netlify it runs 100% in-browser (Pyodide + IndexedDB). When run locally or self-hosted via `uvicorn app.main:app`, it uses the FastAPI REST backend and on-disk SQLite (`backend/data/dq4ml.sqlite`).
22. **Q: How do you ensure browser mode and FastAPI server mode stay consistent?**
    **A:** Both call the exact same `backend/dq4ml/` Python modules (`Service`, `run_paper_study`, `quality_check`) with pinned matching library versions (`scikit-learn 1.7.0`, `xgboost 2.1.4`, `numpy 2.2.5`, `pandas 2.3.3`).
23. **Q: How does Experiment History handle multiple users on a shared FastAPI server?**
    **A:** Every browser generates a UUID workspace token stored in `localStorage` and sent via `X-Workspace-Id`. All SQLite queries filter by `workspace`, isolating datasets and experiments cleanly.
24. **Q: What is the role of the separate Quality Checks tab?**
    **A:** Controlled Experiments test *hypothetical* remediation strategies on controlled injected degradation; Quality Checks (`dq4ml.quality`) is a supporting pre-training audit that inspects a *real* dataset for existing defects (missing/disguised missing values, duplicates, outliers, leakage, label quality) and scores it 0–100 (Grade A–F).
25. **Q: How are uploaded CSVs validated and protected against corrupt files?**
    **A:** `csvio.py` enforces upload size limits, auto-detects UTF-8/Latin-1 encoding and delimiters (comma, semicolon, tab), verifies non-empty tabular structure, hashes bytes with SHA-256, and raises structured `DQError` messages rendered cleanly in the UI.
26. **Q: How does the system keep experiments fast on large datasets like Adult Income (10,000 rows)?**
    **A:** `paper_study.py` applies a deterministic stratified subsample (`max_rows = 2500`, disclosed honestly in `data_preparation.subsampled`) when datasets exceed 2,500 rows so 5 models × 4 conditions × 5 repeats completes quickly without hanging the browser.
27. **Q: What happens if a user tries to inject Missing Values on a target column or Outliers on a categorical column?**
    **A:** `normalize_study_config` validates schema roles and data types before running: missing-value injection only targets feature columns (never target), outlier injection only targets numeric features (raising a clear error if none exist), and mislabeled injection requires a classification target with ≥ 2 classes.
28. **Q: How is reproducibility ensured across runs?**
    **A:** Every split, corruption generator (`np.random.default_rng(seed + r)`), Isolation Forest, out-of-fold splitter, and ML estimator receives deterministic seeds derived from the user's `seed` parameter, and library versions + test fingerprints are saved in the experiment JSON.
29. **Q: How did you verify that the upgraded platform actually works?**
    **A:** Three verification layers: (1) 136 backend pytest tests (`tests/` + `tests_quality/`) covering all 4 issues, 3 severities, 8 strategies, 5 models incl. XGBoost, multiclass, statistical tests, and FastAPI endpoints; (2) Pyodide WASM engine verification (`npm run test:engine`) proving real XGBoost runs in browser WASM; (3) Headless Chromium Playwright end-to-end verification of the full 7-step UI workflow, Quality Checks, History persistence, and CSV/MD/JSON downloads with zero console/network errors.
30. **Q: What are the main limitations and future work?**
    **A:** Current experiments inject one isolated data quality issue at a time on a single uploaded dataset. Future extensions include compound multi-issue degradation (e.g., missingness + label noise simultaneously), multi-dataset meta-learning recommendations, automated hyperparameter tuning under noise, and continuous production data-quality monitoring.
