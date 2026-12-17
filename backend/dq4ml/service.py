"""Application service: the operations behind both the REST API and the
in-browser engine. All inputs are validated here."""
import json
import os
import re
import threading
import uuid
from collections import OrderedDict

from .compare import compare_experiments
from .csvio import parse_csv, read_upload
from .errors import DQError, NotFound
from .experiment import library_versions, normalize_config, preview_corruption, run_experiment
from .limits import SERVER_LIMITS
from .metrics import CLASSIFICATION_METRICS, REGRESSION_METRICS
from .models import MODELS, PAPER_MODELS
from .corruption import DUPLICATE_MODES, OUTLIER_METHODS, PAPER_ISSUES, SEVERITY_PRESETS
from .paper_study import normalize_study_config, run_paper_study
from .profiling import profile_dataset
from .quality import analyze as analyze_quality
from .remediation import CATALOG, PAPER_STRATEGIES
from .schema import analyze_target, apply_overrides, infer_schema
from .store import Store
from .utils import jsonsafe, sha256_bytes

WORKSPACE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SAFE_NAME = re.compile(r"[^A-Za-z0-9 ._()\-]+")


def clean_workspace(ws):
    ws = (ws or "local").strip()
    if not WORKSPACE_RE.match(ws):
        raise DQError("Invalid workspace id.", code="bad_workspace")
    return ws


def safe_filename(name: str) -> str:
    base = os.path.basename(name or "dataset.csv")
    base = SAFE_NAME.sub("_", base).strip(" ._") or "dataset.csv"
    return base[:120]


class Service:
    def __init__(self, store: Store, limits=SERVER_LIMITS, engine_name="server", browser=False, samples_dir=None):
        self.store = store
        self.limits = limits
        self.engine_name = engine_name
        self.browser = browser
        self.samples_dir = samples_dir
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------ meta
    def meta(self):
        return {
            "engine": self.engine_name,
            "versions": library_versions(),
            "limits": self.limits.__dict__,
            "models": MODELS,
            "paper_issues": list(PAPER_ISSUES),
            "paper_models": list(PAPER_MODELS),
            "paper_strategies": {k: list(v) for k, v in PAPER_STRATEGIES.items()},
            "remediation": CATALOG,
            "severity_presets": SEVERITY_PRESETS,
            "outlier_methods": OUTLIER_METHODS,
            "duplicate_modes": DUPLICATE_MODES,
            "metrics": {"classification": CLASSIFICATION_METRICS, "regression": REGRESSION_METRICS},
        }

    # ------------------------------------------------------------ datasets
    def _df(self, row):
        with self._lock:
            if row.id in self._cache:
                self._cache.move_to_end(row.id)
                return self._cache[row.id]
        data = self.store.read_dataset_file(row)
        if sha256_bytes(data) != row.sha256:
            raise DQError("The stored dataset file does not match its checksum.", code="integrity")
        df = parse_csv(data, row.encoding, row.delimiter, self.limits)
        with self._lock:
            self._cache[row.id] = df
            while len(self._cache) > 3:
                self._cache.popitem(last=False)
        return df

    def _dataset_dict(self, row, include_schema=True):
        d = {"id": row.id, "name": row.name, "filename": row.filename, "rows": row.n_rows, "columns": row.n_cols,
             "size_bytes": row.size_bytes, "sha256": row.sha256, "encoding": row.encoding,
             "delimiter": {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}.get(row.delimiter, row.delimiter),
             "created_at": row.created_at, "target": row.target, "task_type": row.task_type}
        if include_schema:
            d["schema"] = json.loads(row.schema_json)
        return d

    def upload(self, workspace, filename, data: bytes, name=None):
        ws = clean_workspace(workspace)
        fname = safe_filename(filename)
        df, info = read_upload(data, fname, self.limits)
        schema = infer_schema(df)
        row = self.store.add_dataset(ws, (name or os.path.splitext(fname)[0])[:200], fname, data, info, schema, sha256_bytes(data))
        out = self._dataset_dict(row)
        out["duplicate_rows"] = int(df.duplicated().sum())
        return out

    def load_sample(self, workspace, key):
        if not self.samples_dir:
            raise DQError("Sample datasets are not available on this engine.", code="no_samples")
        cat = self.samples()
        item = next((s for s in cat if s["key"] == key), None)
        if item is None:
            raise NotFound("Sample", key)
        with open(os.path.join(self.samples_dir, item["file"]), "rb") as fh:
            data = fh.read()
        ds = self.upload(workspace, item["file"], data, name=item["name"])
        if item.get("target"):
            ds = self.update_schema(workspace, ds["id"], {}, item["target"], item.get("task_type"))
        return ds

    def samples(self):
        if not self.samples_dir:
            return []
        path = os.path.join(self.samples_dir, "catalog.json")
        if not os.path.exists(path):
            return []
        with open(path) as fh:
            return json.load(fh)

    def list_datasets(self, workspace):
        return [self._dataset_dict(r, include_schema=False) for r in self.store.list_datasets(clean_workspace(workspace))]

    def get_dataset(self, workspace, ds_id):
        row = self.store.get_dataset(clean_workspace(workspace), ds_id)
        out = self._dataset_dict(row)
        out["target_analysis"] = None
        if row.target:
            # re-derive the target check so a reopened (or refreshed) dataset page shows the same verdict
            out["target_analysis"] = analyze_target(self._df(row), out["schema"], row.target, row.task_type, self.limits)
        return jsonsafe(out)

    def preview(self, workspace, ds_id, rows=20):
        row = self.store.get_dataset(clean_workspace(workspace), ds_id)
        rows = max(1, min(int(rows), 200))
        df = self._df(row)
        return {"columns": list(df.columns), "rows": jsonsafe(df.head(rows).to_dict(orient="records")), "total_rows": int(len(df))}

    def profile(self, workspace, ds_id, target=None, task_type=None):
        row = self.store.get_dataset(clean_workspace(workspace), ds_id)
        df = self._df(row)
        schema = json.loads(row.schema_json)
        target = target or row.target
        task_type = task_type or row.task_type
        out = profile_dataset(df, schema, target, task_type)
        if target:
            out["target_analysis"] = analyze_target(df, schema, target, task_type, self.limits)
        return jsonsafe(out)

    def update_schema(self, workspace, ds_id, overrides=None, target=None, task_type=None):
        ws = clean_workspace(workspace)
        row = self.store.get_dataset(ws, ds_id)
        df = self._df(row)
        base = [dict(c, type=c["inferred_type"], role=c["inferred_role"]) for c in json.loads(row.schema_json)]
        schema = apply_overrides(base, overrides)
        analysis = None
        if target:
            if target not in df.columns:
                raise DQError(f"Target column '{target}' does not exist.", code="unknown_column")
            for c in schema:
                c["is_target"] = c["name"] == target
            analysis = analyze_target(df, schema, target, task_type, self.limits)
            task_type = analysis["task_type"]
        row = self.store.update_dataset(ws, ds_id, schema_json=json.dumps(schema), target=target, task_type=task_type)
        out = self._dataset_dict(row)
        out["target_analysis"] = analysis
        return jsonsafe(out)

    def delete_dataset(self, workspace, ds_id):
        self.store.delete_dataset(clean_workspace(workspace), ds_id)
        with self._lock:
            self._cache.pop(ds_id, None)
        return {"deleted": ds_id}

    # ------------------------------------------------------------ experiments
    def _prepare(self, workspace, cfg):
        ws = clean_workspace(workspace)
        ds_id = (cfg or {}).get("dataset_id")
        if not ds_id:
            raise DQError("Choose a dataset first.", code="no_dataset")
        row = self.store.get_dataset(ws, ds_id)
        df = self._df(row)
        schema = json.loads(row.schema_json)
        ncfg = normalize_config(cfg, df, schema, self.limits)
        return ws, row, df, schema, ncfg

    def validate_config(self, workspace, cfg):
        _, _, _, _, ncfg = self._prepare(workspace, cfg)
        return ncfg

    def corrupt_preview(self, workspace, cfg):
        _, row, df, schema, ncfg = self._prepare(workspace, cfg)
        out = preview_corruption(df, schema, ncfg, self.limits)
        out["config"] = ncfg
        return out


    def quality_check(self, workspace, ds_id, target=None):
        ws = clean_workspace(workspace)
        row = self.store.get_dataset(ws, ds_id)
        df = self._df(row)
        t = target or row.target
        rep = analyze_quality(df, target=t, name=row.name)
        data = rep.to_dict()
        data["markdown"] = rep.to_markdown()
        data["dataset_id"] = row.id
        data["dataset_name"] = row.name
        return jsonsafe(data)

    def run_study(self, workspace, cfg, progress=None):
        ws = clean_workspace(workspace)
        ds_id = (cfg or {}).get("dataset_id")
        if not ds_id:
            raise DQError("Choose a dataset first.", code="no_dataset")
        row = self.store.get_dataset(ws, ds_id)
        df = self._df(row)
        schema = json.loads(row.schema_json)
        ncfg = normalize_study_config(cfg, df, schema, self.limits)
        exp = self.store.create_experiment(ws, row, ncfg, self.engine_name)
        try:
            result = run_paper_study(df, schema, ncfg, limits=self.limits, progress=progress)
        except DQError as e:
            self.store.fail_experiment(ws, exp.id, e.message)
            raise
        except Exception as e:
            self.store.fail_experiment(ws, exp.id, f"Internal error: {type(e).__name__}: {str(e)[:200]}")
            raise
        self.store.finish_experiment(ws, exp.id, result)
        return self.get_experiment(ws, exp.id)

    def run(self, workspace, cfg, progress=None):
        ws, row, df, schema, ncfg = self._prepare(workspace, cfg)
        exp = self.store.create_experiment(ws, row, ncfg, self.engine_name)
        try:
            result = run_experiment(df, schema, ncfg, progress=progress, limits=self.limits, browser=self.browser)
        except DQError as e:
            self.store.fail_experiment(ws, exp.id, e.message)
            raise
        except Exception as e:
            self.store.fail_experiment(ws, exp.id, f"Internal error: {type(e).__name__}")
            raise
        self.store.finish_experiment(ws, exp.id, result)
        return self.get_experiment(ws, exp.id)

    def _exp_dict(self, row, full=True):
        d = {"id": row.id, "dataset_id": row.dataset_id, "dataset_name": row.dataset_name, "study_id": row.study_id,
             "label": row.label, "status": row.status, "created_at": row.created_at, "finished_at": row.finished_at,
             "duration_ms": row.duration_ms, "task_type": row.task_type, "target": row.target, "issue": row.issue,
             "severity": row.severity, "severity_value": row.severity_value, "remediation": row.remediation,
             "model": row.model, "seed": row.seed, "repeats": row.repeats, "primary_metric": row.primary_metric,
             "baseline_score": row.baseline_score, "corrupted_score": row.corrupted_score,
             "remediated_score": row.remediated_score, "recovery_pct": row.recovery_pct,
             "recovery_status": row.recovery_status, "engine": row.engine, "error": row.error}
        if full:
            d["config"] = json.loads(row.config_json)
            d["dataset_meta"] = json.loads(row.dataset_meta_json or "{}")
            d["result"] = json.loads(row.result_json) if row.result_json else None
        return d

    def get_experiment(self, workspace, exp_id):
        return self._exp_dict(self.store.get_experiment(clean_workspace(workspace), exp_id))

    def experiment_section(self, workspace, exp_id, section):
        e = self.get_experiment(workspace, exp_id)
        if e["status"] != "completed":
            raise DQError(f"Experiment is {e['status']}; no {section} is available." + (f" Error: {e['error']}" if e["error"] else ""),
                          code="not_completed")
        r = e["result"]
        if section == "corruption":
            return {"id": exp_id, "config": e["config"]["corruption"], "report": r["corruption"]}
        if section == "remediation":
            return {"id": exp_id, "config": e["config"]["remediation"], "report": r["remediation"]}
        if section == "analysis":
            return {"id": exp_id, "statistics": r["statistics"], "comparison": r["comparison"]}
        if section == "shap":
            return {"id": exp_id, "shap": r["shap"]}
        raise DQError("Unknown section.")

    def history(self, workspace, **filters):
        rows = self.store.list_experiments(clean_workspace(workspace), **filters)
        return [self._exp_dict(r, full=False) for r in rows]

    def delete_experiment(self, workspace, exp_id):
        self.store.delete_experiment(clean_workspace(workspace), exp_id)
        return {"deleted": exp_id}

    def clear_history(self, workspace):
        return {"deleted": self.store.clear_experiments(clean_workspace(workspace))}

    def compare(self, workspace, ids):
        ws = clean_workspace(workspace)
        if not isinstance(ids, list) or len(ids) < 2:
            raise DQError("Select at least two experiments to compare.", code="too_few")
        if len(ids) > 20:
            raise DQError("Compare at most 20 experiments at a time.", code="too_many")
        items, skipped = [], []
        for i in dict.fromkeys(ids):
            row = self.store.get_experiment(ws, i)
            if row.status != "completed" or not row.result_json:
                skipped.append({"id": i, "status": row.status})
                continue
            items.append((row, json.loads(row.result_json), json.loads(row.config_json)))
        if len(items) < 2:
            raise DQError("At least two completed experiments are needed for a comparison.", code="too_few")
        out = compare_experiments(items)
        out["skipped"] = skipped
        return jsonsafe(out)
