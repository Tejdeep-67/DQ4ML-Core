# DQ4ML-Core Architecture

DQ4ML-Core uses a **single-engine, dual-runtime architecture**: the exact same pure-Python scientific package (`backend/dq4ml/`) powers both the FastAPI + SQLite server and the Netlify static browser app (via Pyodide WebAssembly).

## 1. High-Level System Layers

```
┌──────────────────────────────────────────────────────────────────────────┐
│  React 19 + TypeScript + Tailwind v4 + Recharts Frontend (frontend/src) │
│  • Controlled Experiments (/) — 7-Step Paper-Matched Workflow           │
│  • Quality Checks (/quality) — Supporting Pre-Training Audit            │
│  • History (/history) · Results (/experiments/:id) · Paper & Guide      │
└───────────────────┬──────────────────────────────────┬───────────────────┘
                    │ VITE_ENGINE=server (HTTP JSON)   │ VITE_ENGINE=browser (Web Worker RPC)
                    ▼                                  ▼
┌────────────────────────────────────┐   ┌─────────────────────────────────┐
│  FastAPI Backend (backend/app)     │   │  Pyodide 0.29.5 WebAssembly     │
│  • /api/experiments/study (POST)   │   │  • frontend/src/engine/worker.ts│
│  • /api/experiments/run (POST)     │   │  • dq4ml.zip (backend/dq4ml/)   │
│  • /api/datasets/{id}/quality      │   │  • scikit-learn 1.7 + xgboost   │
│  • /api/history, /api/meta         │   │  • IDBFS-persisted SQLite       │
└───────────────────┬────────────────┘   └────────────────┬────────────────┘
                    │                                     │
                    └───────────────┬─────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                  Shared Core Python Engine (backend/dq4ml/)              │
│  • paper_study.py   — 4-Condition × 5-Model × R-Repeat Paper Runner     │
│  • corruption.py    — Train-Only Injection: Missing, Outliers,          │
│                       Duplicates, Mislabeled (+ legacy Imbalance)       │
│  • remediation.py   — 8 Paper Strategies (S1 & S2 per issue), train-only│
│  • models.py        — Logistic Reg, Decision Tree, Random Forest, SVM,  │
│                       XGBoost (XGBLabelWrapper over xgboost 2.1.4)      │
│  • metrics.py       — Accuracy, Precision, Recall, F1-score, ROC-AUC    │
│  • stats.py         — Paired t-test, Wilcoxon Signed-Rank, Shapiro-Wilk,│
│                       McNemar, Holm correction (α = 0.05)               │
│  • quality/         — Pre-training checks, 0-100 scoring, HTML/MD/JSON  │
│  • store.py         — SQLAlchemy + SQLite (datasets & experiments)      │
└──────────────────────────────────────────────────────────────────────────┘
```

## 2. Controlled Experiment Data Flow & Zero-Leakage Guarantee

Inside `backend/dq4ml/paper_study.py` (`run_paper_study`):

1. **Schema Preparation (`schema.py`):** Infers numeric/categorical features, excludes identifier/constant columns, validates classification target.
2. **Stratified Split First:** For each repeat seed `s = seed + r` (`r = 0..repeats-1`), `train_test_split(..., stratify=y)` splits `(X_train, y_train)` and `(X_test, y_test)` **before** any corruption, imputation, scaling, or remediation.
3. **Immutable Test Partition:** `(X_test, y_test)` is snapshotted and its index SHA-256 fingerprint is stored. At the end of every repeat, `assert test_snapshot[0].equals(X_te) and test_snapshot[1].equals(y_te)` proves zero mutation.
4. **Four Training Partitions Created Strictly From `X_train`:**
   - `clean`: untouched training split (natural missing values imputed from train only if present).
   - `degraded`: `G(D_train, Q, S)` for `Q ∈ {missing, outliers, duplicates, mislabeled}` and `S ∈ {5%, 10%, 20%}`.
   - `strategy_1`: `R(D_degraded, M_1)` fitted strictly on degraded train.
   - `strategy_2`: `R(D_degraded, M_2)` fitted strictly on degraded train.
5. **Model Training & Evaluation (`models.py`, `metrics.py`):** Each selected classifier (default all 5 paper models) wraps `StandardScaler` / `OneHotEncoder` inside a `sklearn.pipeline.Pipeline` fitted per condition on its own training set only, then predicts on `X_test` to compute Accuracy, Precision, Recall, F1-score, and ROC-AUC.
6. **Statistical Testing (`stats.py` & `paper_study.py`):** Aligns identical `(model, repeat_seed)` metric pairs across conditions and runs paired t-test + Wilcoxon signed-rank + Shapiro-Wilk + 95% CI at `α = 0.05`.

## 3. REST API Surface (`backend/app/api/`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Runtime health & installed library versions (incl. `xgboost`) |
| `GET` | `/api/meta` | Single source of truth: paper issues, models, S1/S2 strategies, presets |
| `GET` | `/api/samples` | Built-in clean tabular datasets (`breast_cancer`, `adult`, etc.) |
| `POST` | `/api/datasets/upload` | Upload CSV (validated UTF-8/delimiter, SHA-256 stored on disk) |
| `POST` | `/api/datasets/samples/{key}` | Load built-in sample dataset into active workspace |
| `POST` | `/api/datasets/{id}/quality` | Run live `dq4ml.quality.analyze` pre-training audit |
| `POST` | `/api/experiments/study` | Run full paper-matched Controlled Experiment Study (4 conditions × 5 models) |
| `POST` | `/api/experiments/run` | Run single-model + SHAP experiment |
| `GET` | `/api/experiments/{id}/results` | Retrieve saved study or single-run experiment |
| `GET` | `/api/history` | Filterable list of saved experiments per workspace (`X-Workspace-Id`) |
| `DELETE` | `/api/history/{id}` / `/api/history` | Delete one experiment or clear workspace history |

## 4. Persistence & Database Schema (`backend/dq4ml/store.py`)

Two SQLAlchemy tables live in SQLite (`backend/data/dq4ml.sqlite` on server; `/data/dq4ml.sqlite` in IndexedDB on browser):
- `datasets`: `id`, `workspace`, `name`, `filename`, `stored_path`, `sha256`, `n_rows`, `n_cols`, `encoding`, `delimiter`, `schema_json`, `target`, `task_type`, `created_at`.
- `experiments`: `id`, `workspace`, `dataset_id`, `dataset_name`, `status`, `issue`, `severity`, `severity_value`, `remediation`, `model`, `seed`, `repeats`, `primary_metric`, `baseline_score`, `corrupted_score`, `remediated_score`, `recovery_pct`, `recovery_status`, `engine`, `config_json`, `result_json`, `error`, `created_at`, `finished_at`, `duration_ms`.

## 5. Deployment Truth

- **Netlify (`netlify.toml`):** Builds `frontend/` with `VITE_ENGINE=browser`. Runs `scripts/build-engine.mjs` which bundles `pyodide` 0.29.5 wheels (including `scikit-learn 1.7.0` and `xgboost 2.1.4`) plus `dq4ml.zip` into `dist/`. **No backend server or remote database is deployed on Netlify** — everything computes locally inside the user's browser and saves to browser IndexedDB.
- **FastAPI + SQLite (`backend/app/main.py`):** Runs locally or on any Python host (`uvicorn app.main:app --port 8000`) when paired with `VITE_ENGINE=server`.
