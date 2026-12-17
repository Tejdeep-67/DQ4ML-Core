"""JSON entry point used by the in-browser engine (Pyodide web worker).

The browser build runs this same package. The web worker calls
Rpc.call(method, params_json) and gets a JSON string back, so the React app
talks to exactly the same service code as the REST API does.
"""
import json
import os
import traceback

from .errors import DQError
from .limits import BROWSER_LIMITS
from .service import Service
from .store import Store
from .utils import jsonsafe

WS = "local"  # one workspace per browser profile (the data never leaves the browser)


class Rpc:
    def __init__(self, db_path: str, data_dir: str):
        os.makedirs(data_dir, exist_ok=True)
        self.service = Service(Store(f"sqlite:///{db_path}", data_dir), limits=BROWSER_LIMITS,
                               engine_name="browser", browser=True)

    def _dispatch(self, method, p, progress):
        s = self.service
        if method == "meta":
            return s.meta()
        if method == "upload":
            with open(p["path"], "rb") as fh:
                data = fh.read()
            try:
                os.remove(p["path"])
            except OSError:
                pass
            return s.upload(WS, p["filename"], data, name=p.get("name"))
        if method == "list_datasets":
            return s.list_datasets(WS)
        if method == "get_dataset":
            return s.get_dataset(WS, p["id"])
        if method == "preview":
            return s.preview(WS, p["id"], p.get("rows", 20))
        if method == "profile":
            return s.profile(WS, p["id"], p.get("target"), p.get("task_type"))
        if method == "update_schema":
            return s.update_schema(WS, p["id"], p.get("overrides") or {}, p.get("target"), p.get("task_type"))
        if method == "delete_dataset":
            return s.delete_dataset(WS, p["id"])
        if method == "validate":
            return s.validate_config(WS, p["config"])
        if method == "corrupt_preview":
            return s.corrupt_preview(WS, p["config"])
        if method == "run":
            return s.run(WS, p["config"], progress=progress)
        if method == "run_study":
            return s.run_study(WS, p["config"], progress=progress)
        if method == "quality_check":
            return s.quality_check(WS, p["id"], p.get("target"))
        if method == "get_experiment":
            return s.get_experiment(WS, p["id"])
        if method == "section":
            return s.experiment_section(WS, p["id"], p["section"])
        if method == "history":
            return s.history(WS, **{k: v for k, v in (p.get("filters") or {}).items() if v not in (None, "")})
        if method == "delete_experiment":
            return s.delete_experiment(WS, p["id"])
        if method == "clear_history":
            return s.clear_history(WS)
        if method == "compare":
            return s.compare(WS, p["ids"])
        raise DQError(f"Unknown method '{method}'.", code="unknown_method")

    def call(self, method: str, params_json: str = "{}", progress=None) -> str:
        try:
            params = json.loads(params_json or "{}")
            data = self._dispatch(method, params, progress)
            return json.dumps({"ok": True, "data": jsonsafe(data)})
        except DQError as e:
            return json.dumps({"ok": False, "status": e.status, "error": e.to_dict()})
        except Exception as e:  # report, never hide
            tb = traceback.format_exc(limit=3)
            print(tb)
            return json.dumps({"ok": False, "status": 500,
                               "error": {"code": "internal_error", "message": f"Unexpected error in the Python engine ({type(e).__name__}: {str(e)[:200]})."}})
