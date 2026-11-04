"""Spec 21.16 (database persistence) and 21.17 (history retrieval)."""
import json
import os

import pytest

from dq4ml.errors import DQError, NotFound
from dq4ml.service import Service
from dq4ml.store import Store

from .conftest import base_cfg, to_csv_bytes


def test_results_persist_across_restarts(tmp_path, cls_df):
    url, data_dir = f"sqlite:///{tmp_path / 'db.sqlite'}", str(tmp_path / "d")
    s1 = Service(Store(url, data_dir))
    ds = s1.update_schema("ws", s1.upload("ws", "c.csv", to_csv_bytes(cls_df))["id"], {}, "label")
    exp = s1.run("ws", base_cfg(ds["id"]))
    s2 = Service(Store(url, data_dir))          # "restart"
    again = s2.get_experiment("ws", exp["id"])
    assert again["result"]["comparison"] == exp["result"]["comparison"]
    assert again["status"] == "completed"
    assert s2.get_dataset("ws", ds["id"])["target"] == "label"


def test_reopened_dataset_keeps_target_check(service, cls_dataset, cls_df):
    # a refreshed dataset page must show the same target verdict as right after confirming it
    again = service.get_dataset("ws", cls_dataset["id"])
    assert again["target_analysis"]["valid"] is True
    assert again["target_analysis"]["task_type"] == "classification"
    assert again["target_analysis"] == cls_dataset["target_analysis"]
    fresh = service.upload("ws", "n.csv", to_csv_bytes(cls_df))
    assert service.get_dataset("ws", fresh["id"])["target_analysis"] is None


def test_history_filters_search_and_delete(service, cls_dataset, reg_dataset):
    a = service.run("ws", base_cfg(cls_dataset["id"], label="median run"))
    b = service.run("ws", base_cfg(cls_dataset["id"], remediation={"method": "knn"}))
    c = service.run("ws", {"dataset_id": reg_dataset["id"], "target": "y", "issue": "missing",
                           "remediation": {"method": "mean"}, "model": {"name": "linear_regression"},
                           "explain": {"enabled": False}})
    assert len(service.history("ws")) == 3
    assert [e["id"] for e in service.history("ws", search="median run")] == [a["id"]]
    assert {e["id"] for e in service.history("ws", task_type="regression")} == {c["id"]}
    assert {e["id"] for e in service.history("ws", model="logistic_regression")} == {a["id"], b["id"]}
    summary = service.history("ws")[0]
    assert "result" not in summary and summary["recovery_status"] is not None
    service.delete_experiment("ws", b["id"])
    with pytest.raises(NotFound):
        service.get_experiment("ws", b["id"])
    assert service.clear_history("ws")["deleted"] == 2


def test_workspaces_are_isolated(service, cls_dataset):
    e = service.run("ws", base_cfg(cls_dataset["id"]))
    assert service.history("someone-else") == []
    with pytest.raises(NotFound):
        service.get_experiment("someone-else", e["id"])
    with pytest.raises(NotFound):
        service.get_dataset("someone-else", cls_dataset["id"])


def test_failed_experiment_is_recorded_and_data_survives(service, cls_dataset):
    cfg = base_cfg(cls_dataset["id"], corruption={"severity": "high"}, remediation={"method": "drop_rows", "params": {"max_drop_fraction": 0.05}})
    with pytest.raises(DQError):
        service.run("ws", cfg)
    hist = service.history("ws")
    assert hist[0]["status"] == "failed" and "Row deletion" in hist[0]["error"]
    ok = service.run("ws", base_cfg(cls_dataset["id"]))          # dataset still usable
    assert ok["status"] == "completed"


def test_large_data_not_stored_in_db(service, cls_dataset):
    e = service.run("ws", base_cfg(cls_dataset["id"]))
    row = service.store.get_experiment("ws", e["id"])
    assert len(row.result_json) < 400_000
    assert "rows" not in json.loads(row.dataset_meta_json) or isinstance(json.loads(row.dataset_meta_json)["rows"], int)


def test_delete_dataset_keeps_experiment_snapshot(service, cls_dataset):
    e = service.run("ws", base_cfg(cls_dataset["id"]))
    service.delete_dataset("ws", cls_dataset["id"])
    kept = service.get_experiment("ws", e["id"])
    assert kept["dataset_id"] is None and kept["dataset_meta"]["name"] == "cls"
