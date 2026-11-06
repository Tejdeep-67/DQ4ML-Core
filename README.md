# DQ4ML-Core

**A data quality platform for machine learning on tabular data.** Two halves that share one engine and one site:

1. **Quality checks (new in 1.1)** - find what is wrong with a dataset *before* a model trains on it: missing and disguised-missing values,
   duplicates, outliers, wrong types, label errors, target leakage, train/test drift. A transparent 0-100 score, JSON/Markdown/HTML reports, a
   **CLI**, a **scikit-learn gate**, a **pandas accessor**, a **GitHub Action**, a **plugin API** for your own checks and a **dashboard**.
   Measured on public datasets with injected problems: [docs/BENCHMARK.md](docs/BENCHMARK.md).
2. **Controlled experiments** - measure how much a data quality problem *costs* a model and how much a remediation wins back (the original
   DQ4ML-Core major project; see [Experiments](#experiments)).

**Live:** https://dq4ml-core.netlify.app (experiments, in your browser) and https://dq4ml-core.netlify.app/dashboard/ (quality dashboard with sample reports).

B.Tech CSE (Data Science) major project, RVR & JC College of Engineering, Guntur.

## Quality checks in 60 seconds

```bash
pip install ./backend                                  # numpy, pandas, scipy, scikit-learn only
dq4ml check data/samples/adult_income_10k.csv --target income --format json,html --out report
# -> adult_income_10k.csv: score 94.34 (B) - 0 errors, 6 warnings, 4 notes in about 2 s
```

```python
import pandas as pd
from dq4ml.quality import analyze
report = analyze(pd.read_csv("data.csv"), target="label")
report.score, report.grade, report.dimensions
report.save("report.html")                              # one offline HTML file, the same page as the hosted dashboard
```

```python
from sklearn.pipeline import make_pipeline
from dq4ml.quality.sklearn import DataQualityGate
pipe = make_pipeline(DataQualityGate(fail_under=70, on_fail="raise"), preprocessing, model)   # fails fast on bad training data, warns on drift at predict time
```

```yaml
- uses: Tejdeep-67/DQ4ML-Core@main          # GitHub Action: annotations, job summary, report artifact, quality gate
  with: { file: data/train.csv, target: label, fail-under: "80" }
```

![Quality dashboard](documentation/images/quality-dashboard.jpg)

| Guide | |
|---|---|
| [docs/QUALITY.md](docs/QUALITY.md) | all checks, the score, CLI, scikit-learn, pandas, dashboard |
| [docs/PLUGINS.md](docs/PLUGINS.md) | write your own check (a function and a decorator) |
| [docs/CI.md](docs/CI.md) | GitHub Action and other CI |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | method, results and limitations on 7 public datasets |

**What is verified, and what is not.** The 42 library tests, the 83 experiment-engine tests, the frontend tests and a real-Chromium
check of the dashboard pass (commands below). The benchmark numbers are measured by the scripts in this repository; the checks were designed while looking at
the same datasets, so they are not a hold-out estimate (BENCHMARK.md section 11). The GitHub Action (`action.yml`) and its example workflows were only run locally (the action's shell step executed against the CLI by `scripts/test_action_step.py`); they have **not** run on GitHub yet, see [docs/CI.md](docs/CI.md).

## Experiments

DQ4ML-Core measures how much a data quality problem costs a model, and how much of that
loss a remediation technique wins back. It injects missing values, class imbalance or
outliers into the training data at a chosen severity, applies a remediation technique,
and compares a **baseline**, a **corrupted** and a **remediated** model on the same clean
test rows, with recovery percentages, statistical tests and SHAP explanations. In the hosted version every
model is trained by a real Python engine (scikit-learn, compiled to WebAssembly) inside
your browser; datasets and history stay on your device.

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
cd backend && python -m pytest tests_quality -c /dev/null --rootdir=.   # 42 tests of the quality library (core dependencies only)
python scripts/test_dashboard.py       # real Chromium: report page, filters, compare, phone width (needs playwright)
python scripts/test_action_step.py     # runs action.yml's shell step against the CLI (needs pyyaml)
cd backend && pytest                  # 83 tests: upload, profiling, corruption, remediation,
                                      # evaluation, leakage, reproducibility, stats, SHAP, storage, API
cd frontend && npm test               # 10 unit tests (formatting, REST client)
cd frontend && npm run engine && npm run test:engine   # the browser engine in Node: full experiments
cd frontend && npm run test:e2e -- http://localhost:4173   # real Chromium end to end (needs a Chromium)
python scripts/cross_engine_check.py  # after test:engine: same experiment in CPython → identical metrics
```

## Experiment benchmark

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

- [Quality checks guide](docs/QUALITY.md), [plugins](docs/PLUGINS.md), [CI](docs/CI.md), [benchmark](docs/BENCHMARK.md)
- [Project report](documentation/report.md) — abstract to conclusion, sections 1–23
- [Architecture](documentation/architecture.md) — components, workflow, database schema, API
- [User guide](documentation/user-guide.md) — how to run an experiment and read the results
- [Benchmark results](documentation/results/README.md)

## Repository layout

```
backend/        FastAPI app (app/), the research engine (dq4ml/) and the quality library (dq4ml/quality/), pytest suites (tests/, tests_quality/)
frontend/       React + TypeScript UI, engine clients, Pyodide build scripts
data/samples/   public datasets used by "Load sample" (licences in data/samples/README.md)
scripts/        experiment benchmark, quality benchmark (quality_benchmark.py), report builders, dashboard test
action.yml      GitHub Action (data quality gate)
docs/           quality guides, BENCHMARK.md, benchmark CSVs (docs/results/quality)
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
