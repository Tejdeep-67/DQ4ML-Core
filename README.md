# DQ4ML-Core

**Controlled Data Quality Remediation Platform for Tabular Machine Learning** — built to match the research paper *"Evaluating Data Quality Remediation for Machine Learning on Tabular Data"* (Mannava Lohith Surya, Swathi Nelavalli, Karnati Jagadeesh Kumar, Kellampalli Tejdeep — Department of CSE (Data Science), RVR & JC College of Engineering, Guntur).

## What DQ4ML-Core Does

DQ4ML-Core puts **Controlled Data Quality Experiments** at the center of the application, with **Pre-Training Quality Checks** available as a clearly separated supporting feature:

1. **Controlled Experiments (Primary Feature — Home `/`):**
   Guided 7-step research workflow:
   `1. Upload Dataset → 2. Select Data Issue → 3. Select Severity → 4. Apply Remediation → 5. Run Models → 6. Compare Results → 7. Download Results`
   - **Four data quality issues** (injected strictly into the training split; test split stays clean & byte-identical):
     - **Missing Values** (`missing`)
     - **Outliers** (`outliers`)
     - **Duplicate Records** (`duplicates`)
     - **Mislabeled Data** (`mislabeled`)
   - **Three severity levels:** **Low (5%)**, **Medium (10%)**, **High (20%)** (plus optional Low → Medium → High severity curve).
   - **Two remediation strategies per issue** evaluated side-by-side (`Clean` vs `Degraded` vs `Strategy 1` vs `Strategy 2`), fitted exclusively on the degraded training partition:
     - *Missing Values:* **Strategy 1** Median/Mode Imputation vs **Strategy 2** KNN Imputation
     - *Outliers:* **Strategy 1** IQR Capping (Winsorisation) vs **Strategy 2** Isolation Forest Detection & Inlier Median Restoration
     - *Duplicate Records:* **Strategy 1** Exact Duplicate Removal vs **Strategy 2** Near-Duplicate & Conflict Consolidation
     - *Mislabeled Data:* **Strategy 1** Out-of-Fold Confidence Filtering vs **Strategy 2** Cross-Validated Label Correction
   - **Five classification models:** Logistic Regression, Decision Tree, Random Forest, Support Vector Machine (SVM), and **XGBoost** (`xgboost==2.1.4`).
   - **Five evaluation metrics:** Accuracy, Precision, Recall, F1-score, and ROC-AUC (binary & multiclass).
   - **Valid paired statistical comparisons (α = 0.05):** Paired t-test & Wilcoxon signed-rank test (with Shapiro-Wilk normality check & 95% CI) across repeated stratified splits comparing Strategy 1 vs Strategy 2, Clean vs Degraded, and Degraded vs each strategy, plus a data-driven Remediation Recommendation.
   - **Exportable results:** Download Metrics CSV, Research Summary Markdown (`.md`), and Full JSON report.
2. **Quality Checks (Supporting Feature — `/quality` & CLI):**
   Audit any tabular CSV *before* training for existing missing/disguised-missing values, duplicates, outliers, type errors, label issues, target leakage, and train/test drift (`dq4ml.quality.analyze` — 0–100 score, A–F grade, JSON/Markdown/HTML reports, CLI, scikit-learn `DataQualityGate`, GitHub Action).
3. **Experiment History (`/history`) & Single-Model + SHAP Workbench (`/experiment/new`):**
   Every controlled study and single-model experiment persists in SQLite (server mode) or IndexedDB-backed SQLite (browser mode).

## Honest Deployment Architecture

DQ4ML-Core runs the **exact same Python engine (`backend/dq4ml`)** in two modes — no cloud backend is claimed unless actually deployed:

| Mode | Where It Runs | Python Engine | Database / Persistence |
|---|---|---|---|
| **Static Hosted (Netlify)** (`VITE_ENGINE=browser`) | Client browser (`https://dq4ml-core.netlify.app`) | Pyodide 0.29.5 WebAssembly (`scikit-learn 1.7.0`, **`xgboost 2.1.4`**, `pandas 2.3.3`, `scipy 1.14.1`) | Browser-local SQLite persisted in IndexedDB (no remote server or remote DB) |
| **Full-Stack Local / Self-Hosted** (`VITE_ENGINE=server`) | Local machine or Python server (`uvicorn app.main:app`) | Native CPython FastAPI backend (`backend/app/main.py`) | On-disk SQLite (`backend/data/dq4ml.sqlite`) + uploaded CSV storage |

## Quick Start (Full-Stack Local Mode)

### 1. Backend (FastAPI + SQLite)
```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
```
Interactive Swagger API docs open at `http://127.0.0.1:8000/docs`.

### 2. Frontend (React + Vite)
```bash
cd frontend
npm install
VITE_ENGINE=server VITE_API_URL=http://127.0.0.1:8000 npm run dev
```
Open `http://localhost:5173`.

### 3. Production Browser-Only Build (Netlify)
```bash
cd frontend
npm run build   # downloads/verifies Pyodide wheels incl. xgboost, zips backend/dq4ml, builds dist/
```

## Verification & Tests

```bash
# Backend unit, paper-study, API & quality library tests (136 tests)
cd backend && pytest tests tests_quality -q

# Frontend unit tests (10 tests)
cd frontend && npm test

# In-browser Pyodide WASM engine verification (incl. real XGBoost 5-model study)
cd frontend && npm run engine && npm run test:engine
```

## Documentation

| Document | Contents |
|---|---|
| [`documentation/viva-and-learning-guide.md`](documentation/viva-and-learning-guide.md) | **Complete Project Learning & Viva Guide** (architecture, paper math, all 4 issues, 8 strategies, 5 models, stats, APIs, deployment & 30 examiner Q&As) |
| [`documentation/architecture.md`](documentation/architecture.md) | System architecture, data flow, dual runtime, FastAPI & SQLite design |
| [`documentation/user-guide.md`](documentation/user-guide.md) | Step-by-step guide to the 7-step Controlled Experiment workflow & Quality Checks |
| [`documentation/report.md`](documentation/report.md) | Full B.Tech major project report & reproducible benchmark discussion |
| [`docs/QUALITY.md`](docs/QUALITY.md) | Supporting `dq4ml.quality` library, CLI, scikit-learn gate & plugin API |
