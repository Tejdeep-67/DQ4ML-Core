# DQ4ML-Core

**Controlled data quality experiments for tabular machine learning.**

DQ4ML-Core measures how much a data quality problem costs a model, and how much of that
loss a remediation technique wins back. It injects missing values, class imbalance or
outliers into the training data at a chosen severity, applies a remediation technique,
and compares a **baseline**, a **corrupted** and a **remediated** model on the same clean
test rows, with recovery percentages, statistical tests and SHAP explanations.

**Live:** https://dq4ml-core.netlify.app — no account needed. In the hosted version every
model is trained by a real Python engine (scikit-learn, compiled to WebAssembly) inside
your browser; datasets and history stay on your device.

B.Tech CSE (Data Science) major project, RVR & JC College of Engineering, Guntur.

![Results page](documentation/images/results.jpg)

## What it does

| Step | Implemented as |
|---|---|
| Upload & validate | CSV with automatic encoding (UTF-8 / Latin-1) and delimiter (`,` `;` tab `\|`) detection, size/row/column limits, clear errors |
| Profile | column types and roles (identifier/constant detection, overrides), missing values and pattern, distributions, IQR outliers, class balance, target check |
| Corrupt (training data only) | missing values (MCAR, random or per column), class imbalance (undersample one class to a ratio), outliers (extreme ±k·σ or IQR-based); low / medium / high / custom severity |
| Remediate (fitted on training data only) | mean, median, mode, KNN imputation, row deletion, column deletion · random over-/undersampling, SMOTE / SMOTE-NC · IQR removal, IQR capping, median replacement |
| Train | Logistic Regression, Decision Tree, Random Forest, KNN, SVM · Linear Regression, Decision Tree, Random Forest, KNN regressors |
| Evaluate | accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, confusion matrices · MAE, MSE, RMSE, R² — all from real predictions |
| Recovery | (remediated − corrupted) / (baseline − corrupted) × 100 (mirrored for errors), only when corruption caused a measurable loss |
| Statistics | McNemar (exact or χ²) on paired predictions, Wilcoxon signed-rank on paired errors and across repeated runs, paired t-test, Holm–Bonferroni; honest "not enough data" messages |
| Explain | exact TreeSHAP and linear SHAP, Kernel SHAP for KNN/SVM, additivity check, beeswarm and per-condition importance |
| Save & compare | SQLite history (search, filter, delete), refresh-safe result pages, multi-experiment comparison with rankings and pairwise tests, one-click studies (sweep remediation, severity or model) |

See the [methodology](documentation/report.md#10-methodology) and the
[architecture](documentation/architecture.md) for details.

## Run it locally

Requirements: Python 3.11+ and Node.js 20+.

### 1. Backend (FastAPI)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # http://127.0.0.1:8000 (API docs at /docs)
```

Configuration (environment variables, all optional): `DQ4ML_DATABASE_URL`
(default SQLite file in `backend/data/`), `DQ4ML_DATA_DIR`, `DQ4ML_SAMPLES_DIR`,
`DQ4ML_CORS_ORIGINS`, `DQ4ML_LOG_LEVEL`.

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev                          # http://localhost:5173, talks to the backend on :8000
```

### 3. The in-browser build (what Netlify serves)

```bash
cd frontend
npm run build                        # bundles Pyodide + the dq4ml package, then builds the app
npm run preview                      # http://localhost:4173, no Python server needed
```

`npm run build` downloads the Pyodide packages once (about 44 MB, hash-checked) into
`public/pyodide/`. Deployment settings are in [`netlify.toml`](netlify.toml).

## Tests

```bash
cd backend && pytest                  # 83 tests: upload, profiling, corruption, remediation,
                                      # evaluation, leakage, reproducibility, stats, SHAP, storage, API
cd frontend && npm test               # 10 unit tests (formatting, REST client)
cd frontend && npm run engine && npm run test:engine   # the browser engine in Node: full experiments
cd frontend && npm run test:e2e -- http://localhost:4173   # real Chromium end to end (needs a Chromium)
python scripts/cross_engine_check.py  # after test:engine: same experiment in CPython → identical metrics
```

## Benchmark

`scripts/run_benchmark.py` runs a grid of experiments on the bundled public datasets and
`scripts/summarize_benchmark.py` turns them into tables and figures (needs `pip install matplotlib`):

```bash
python scripts/run_benchmark.py --out documentation/results --repeats 7 --workers 8
MPLBACKEND=Agg python scripts/summarize_benchmark.py documentation/results
```

Our run: 252 configurations × 7 runs (184 completed, 68 refused by the engine's data-loss
guards, 0 failed), about 3.2 CPU-hours. The results, with the exact settings, are in
[`documentation/results`](documentation/results/README.md) and discussed in the
[report](documentation/report.md#19-results-and-discussion).

## Documentation

- [Project report](documentation/report.md) — abstract to conclusion, sections 1–23
- [Architecture](documentation/architecture.md) — components, workflow, database schema, API
- [User guide](documentation/user-guide.md) — how to run an experiment and read the results
- [Benchmark results](documentation/results/README.md)

## Repository layout

```
backend/        FastAPI app (app/) and the research engine (dq4ml/), pytest suite
frontend/       React + TypeScript UI, engine clients, Pyodide build scripts
data/samples/   public datasets used by "Load sample" (licences in data/samples/README.md)
scripts/        benchmark runner, cross-engine check
documentation/  report, architecture, user guide, benchmark results
references/     pointer to the DQ4AI reference project
```

## Credits

- The experimental idea follows Budach et al., *The Effects of Data Quality on Machine
  Learning Performance* (arXiv:2207.14529) and their
  [DQ4AI](https://github.com/HPI-Information-Systems/DQ4AI) code (MIT), used as a
  conceptual reference only; no code was copied.
- Built on scikit-learn, imbalanced-learn, pandas, NumPy, SciPy, SQLAlchemy, FastAPI,
  Pyodide, React, Vite, Tailwind CSS and Recharts.
- Sample datasets: UCI Machine Learning Repository and scikit-learn (see `data/samples/README.md`).
