# System architecture

This document describes how DQ4ML-Core is built: the components, the experiment
workflow, the storage schema and the API. Everything described here is implemented
in this repository unless it is listed under *Future enhancements* in the
[report](report.md#21-future-enhancements).

## 1. Components

```mermaid
flowchart LR
    subgraph Browser
        UI["React + TypeScript UI<br/>(Vite, Tailwind, Recharts)"]
        EI["Engine interface<br/>frontend/src/engine"]
        UI --> EI
    end

    subgraph Hosted["Static hosting (Netlify)"]
        WW["Web worker<br/>Pyodide 0.29.5 (CPython → WebAssembly)"]
        PKG1["backend/dq4ml<br/>(zipped at build time)"]
        IDB[("IndexedDB<br/>SQLite file + dataset files")]
        WW --> PKG1
        PKG1 --> IDB
    end

    subgraph Local["Local / server deployment"]
        API["FastAPI app<br/>backend/app"]
        PKG2["backend/dq4ml"]
        DB[("SQLite via SQLAlchemy<br/>backend/data/dq4ml.sqlite")]
        FS[("Dataset files<br/>backend/data/datasets")]
        API --> PKG2
        PKG2 --> DB
        PKG2 --> FS
    end

    EI -- "VITE_ENGINE=browser<br/>postMessage" --> WW
    EI -- "VITE_ENGINE=server<br/>HTTP /api/*" --> API
```

The research logic lives in one Python package, `backend/dq4ml`. It is used by two
front doors:

| Front door | Where it runs | Used for |
|---|---|---|
| `backend/app` (FastAPI) | a Python process (local machine or a server) | development, large datasets, the REST API |
| `frontend/src/engine/worker.ts` (Pyodide) | a web worker in the visitor's browser | the hosted Netlify site, where no Python server is available |

Both call the same `Service` class (`dq4ml/service.py`), so a given configuration
produces the same numbers in both. `scripts/cross_engine_check.py` checks this:
the same experiment run in CPython and in Pyodide gives identical metrics and SHAP
values that agree to about 1e-17.

### Package layout

```
backend/
  app/                 FastAPI: routes (api/), request schemas (schemas/), config + logging (core/)
  dq4ml/
    csvio.py           CSV reading: encoding + delimiter detection, size/row limits
    schema.py          column type/role inference, user overrides, target analysis
    profiling.py       dataset profile: missing values, distributions, IQR outliers, class balance
    corruption.py      controlled injection of missing values, imbalance, outliers
    remediation.py     imputation, resampling and outlier treatment (fitted on training data only)
    models.py          model registry, hyper-parameter validation, sklearn pipelines
    metrics.py         classification and regression metrics from real predictions
    recovery.py        recovery % with guards against misleading values
    stats.py           McNemar, Wilcoxon signed-rank, paired t-test, Holm–Bonferroni
    explain/           TreeSHAP, linear SHAP and Kernel SHAP implementations
    experiment.py      the controlled experiment runner (split → corrupt → remediate → train ×3)
    compare.py         multi-experiment comparison, rankings and pairwise tests
    store.py           SQLAlchemy models and storage (SQLite)
    service.py         the API both front doors call
    rpc.py             JSON entry point for the browser worker
  tests/               pytest suite
frontend/
  src/engine/          REST client, Pyodide worker, shared types
  src/pages/           Overview, Datasets, Dataset detail, New experiment, Results, Analysis, History, Compare, Methodology
  scripts/             build-engine.mjs (bundles Pyodide + dq4ml), test-engine.mjs, e2e.mjs
data/samples/          public sample datasets + catalog.json
scripts/               benchmark runner, cross-engine check
documentation/         this documentation and the benchmark results
```

## 2. Experiment workflow

```mermaid
flowchart TD
    A[Upload CSV] --> B[Detect encoding + delimiter<br/>validate size, rows, columns]
    B --> C[Infer column types and roles<br/>profile the dataset]
    C --> D[User confirms target + task type]
    D --> E[User configures issue, severity,<br/>remediation, model, split, repeats]
    E --> F{for each run r = 1..R<br/>seed = s + r - 1}
    F --> G[Drop rows with missing target<br/>seeded train/test split]
    G --> H[Impute pre-existing missing values<br/>with train-only statistics]
    H --> I[Clean training set]
    H --> T[(Clean test set<br/>never modified)]
    I --> J[Inject the issue into a copy<br/>of the training set]
    J --> K[Corrupted training set]
    K --> L[Fit + apply remediation<br/>on the corrupted training set]
    L --> M[Remediated training set]
    I --> N1[Train model → baseline]
    K --> N2[Train model → corrupted]
    M --> N3[Train model → remediated]
    N1 & N2 & N3 --> O[Predict the same clean test rows]
    T --> O
    O --> P[Metrics per condition]
    P --> F
    F -->|all runs done| Q[Aggregate: mean, std, median<br/>recovery %]
    Q --> R1[McNemar / Wilcoxon on run-1 test rows<br/>Wilcoxon + paired t across runs<br/>Holm correction]
    Q --> S[SHAP on a seeded sample of test rows<br/>for the three run-1 models]
    R1 & S --> U[(Save configuration + results)]
    U --> V[Results, Analysis, History, Compare pages]
```

Leakage controls built into this workflow:

1. The split happens before any corruption or remediation.
2. Pre-existing missing values are imputed with statistics from the training part only.
3. Corruption and remediation only ever see the training partition.
4. Scaling and one-hot encoding are steps inside each model's scikit-learn `Pipeline`, fitted per condition.
5. The test rows are fingerprinted (`split.test_fingerprint`); every condition is evaluated on the same fingerprint.

`backend/tests/test_experiment.py` checks these properties (for example that the
scaler is fitted on training rows only and that resampling never changes the test set).

## 3. Storage

### Server (FastAPI)

SQLite through SQLAlchemy 2. The database URL is `DQ4ML_DATABASE_URL`
(default `sqlite:///backend/data/dq4ml.sqlite`). Uploaded files are stored on disk
under `DQ4ML_DATA_DIR/datasets/<workspace>/`, not inside the database; the row keeps
the path and a SHA-256 checksum that is verified on every read.

### Browser (Netlify build)

The same SQLite schema, stored as a file inside Pyodide's virtual file system,
which is mounted on IndexedDB (Emscripten IDBFS) and synced after every write.
Nothing is uploaded; another visitor cannot see it.

### Schema

```mermaid
erDiagram
    datasets ||--o{ experiments : "dataset_id (SET NULL on delete)"
    datasets {
        string id PK "uuid"
        string workspace "per-browser id; scopes all queries"
        string name
        string filename
        string stored_path "file on disk / IDBFS"
        string sha256 "verified on read"
        int size_bytes
        int n_rows
        int n_cols
        string encoding
        string delimiter
        string created_at
        text schema_json "inferred types/roles + overrides"
        string target
        string task_type
    }
    experiments {
        string id PK "uuid"
        string workspace
        string dataset_id FK
        string dataset_name
        string study_id "groups a sweep"
        string label
        string status "running | completed | failed"
        string created_at
        string finished_at
        float duration_ms
        string task_type
        string target
        string issue
        string severity
        float severity_value
        string remediation
        string model
        int seed
        int repeats
        string primary_metric
        float baseline_score
        float corrupted_score
        float remediated_score
        float recovery_pct
        string recovery_status
        string engine "server | browser"
        text config_json "normalised configuration"
        text dataset_meta_json "name, rows, columns, sha256"
        text result_json "metrics, statistics, SHAP, per-run values"
        text error
    }
```

The summary columns (scores, recovery, issue, model…) exist so that the history page
can filter and sort without parsing `result_json`. Paired predictions of run 1 are
kept inside `result_json` (for test sets up to 5,000 rows) so that two experiments
on the same split can be compared with McNemar's test later.

**Privacy.** There is no login. The server scopes every query by a random
workspace id that each browser generates and sends as `X-Workspace-Id`; a request
for another workspace's id returns 404. There are no shared or public records.

## 4. REST API

All routes are under `/api`. Errors are JSON: `{"error": {"code", "message", "details?"}}`
with status 400 (bad input, including files over the size limit), 404 (unknown id), 422 (request
schema validation) or 500 (unexpected error, logged). Interactive docs: `http://127.0.0.1:8000/docs` when the server runs.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness + versions |
| GET | `/api/meta` | models, remediation catalogue, severity presets, metrics, limits |
| GET | `/api/samples` | bundled sample datasets |
| POST | `/api/datasets/upload` | upload a CSV (multipart `file`) |
| POST | `/api/datasets/samples/{key}` | load a sample dataset |
| GET | `/api/datasets` | list datasets |
| GET | `/api/datasets/{id}` | dataset + schema + target check |
| GET | `/api/datasets/{id}/preview?rows=` | first rows |
| GET | `/api/datasets/{id}/profile` | full profile |
| PUT | `/api/datasets/{id}/schema` | type/role overrides, target, task type |
| DELETE | `/api/datasets/{id}` | delete a dataset (experiments keep their results) |
| POST | `/api/experiments/validate` | normalise + validate a configuration |
| POST | `/api/experiments/corrupt` | preview corruption on the first split |
| POST | `/api/experiments/remediate` | preview corruption + remediation |
| POST | `/api/experiments/run` | run and save an experiment |
| POST | `/api/experiments/compare` | compare saved experiments (`{"ids": [...]}`) |
| GET | `/api/experiments/{id}/results` | metrics and comparison |
| GET | `/api/experiments/{id}/corruption` | corruption report |
| GET | `/api/experiments/{id}/remediation` | remediation report |
| GET | `/api/experiments/{id}/analysis` | statistical tests |
| GET | `/api/experiments/{id}/shap` | SHAP output |
| GET | `/api/history` | list experiments (`search`, `issue`, `model`, `task_type`, `status`, `dataset_id`, `study_id`) |
| GET | `/api/history/{id}` | full saved experiment |
| DELETE | `/api/history/{id}` | delete one experiment |
| DELETE | `/api/history?confirm=true` | delete all experiments of this workspace |

### Example configuration

```json
{
  "dataset_id": "…",
  "target": "diagnosis",
  "issue": "missing",
  "corruption": { "severity": "medium", "strategy": "random" },
  "remediation": { "method": "median" },
  "model": { "name": "logistic_regression", "params": { "C": 1.0 } },
  "split": { "test_size": 0.2, "seed": 42 },
  "repeats": 7,
  "primary_metric": "f1",
  "explain": { "enabled": true, "rows": 100, "kernel_samples": 512 }
}
```

## 5. The in-browser engine

`frontend/scripts/build-engine.mjs` runs before every production build:

1. copies the Pyodide 0.29.5 runtime from `node_modules/pyodide` to `public/pyodide/`;
2. downloads the wheels the engine needs (NumPy, pandas, SciPy, scikit-learn,
   SQLAlchemy, sqlite3 and their dependencies) from the Pyodide CDN and checks each
   against the SHA-256 in `pyodide-lock.json`, so the site serves them itself;
3. adds the pure-Python `imbalanced-learn` 0.14.0 wheel from PyPI (hash-checked);
4. zips `backend/dq4ml` into `public/engine/dq4ml.zip` with a content hash.

At runtime `worker.ts` loads Pyodide, installs those packages, unpacks the engine,
mounts IndexedDB and creates `dq4ml.rpc.Rpc`. The page calls methods by name; each
call returns JSON. Requests are processed one at a time. A Web Lock makes sure only
one tab owns the local database. The runtime and packages are about 44 MB of files
(cached by the browser after the first visit); start-up took 11–13 s in our headless
Chromium runs against the live site.

`frontend/scripts/test-engine.mjs` runs the same bundle in Node and checks a full
experiment, regression run, history and reload.
