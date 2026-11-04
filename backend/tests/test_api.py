"""Spec 21.20 and the REST API end to end (status codes, error format, workspaces)."""
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

from .conftest import make_classification_df, to_csv_bytes

H = {"X-Workspace-Id": "alice"}


@pytest.fixture
def client(tmp_path):
    s = Settings(data_dir=str(tmp_path / "data"))
    return TestClient(create_app(s))


def test_full_flow(client):
    assert client.get("/api/health").json()["ok"] is True
    meta = client.get("/api/meta").json()
    assert "random_forest" in meta["models"] and "smote" in meta["remediation"]["imbalance"]
    r = client.post("/api/datasets/upload", headers=H, files={"file": ("d.csv", to_csv_bytes(make_classification_df()), "text/csv")})
    assert r.status_code == 201
    ds = r.json()
    assert client.get(f"/api/datasets/{ds['id']}/preview?rows=5", headers=H).json()["rows"].__len__() == 5
    r = client.put(f"/api/datasets/{ds['id']}/schema", headers=H, json={"target": "label", "overrides": {"x3": {"role": "excluded"}}})
    assert r.status_code == 200 and r.json()["target_analysis"]["valid"]
    prof = client.get(f"/api/datasets/{ds['id']}/profile", headers=H).json()
    assert prof["target"]["kind"] == "classification"
    cfg = {"dataset_id": ds["id"], "target": "label", "issue": "missing", "corruption": {"severity": "low"},
           "remediation": {"method": "mode"}, "model": {"name": "knn"}, "explain": {"rows": 10, "kernel_samples": 128}}
    prev = client.post("/api/experiments/corrupt", headers=H, json=cfg).json()
    assert prev["corruption"]["cells_modified"] > 0 and "remediation" in prev
    r = client.post("/api/experiments/run", headers=H, json=cfg)
    assert r.status_code == 201
    eid = r.json()["id"]
    for section in ("results", "corruption", "remediation", "analysis", "shap"):
        assert client.get(f"/api/experiments/{eid}/{section}", headers=H).status_code == 200
    assert client.get("/api/history", headers=H).json()[0]["id"] == eid
    assert client.get(f"/api/history/{eid}", headers=H).json()["status"] == "completed"
    r2 = client.post("/api/experiments/run", headers=H, json={**cfg, "remediation": {"method": "knn"}}).json()
    cmp = client.post("/api/experiments/compare", headers=H, json={"ids": [eid, r2["id"]]})
    assert cmp.status_code == 200 and cmp.json()["n"] == 2
    assert client.delete(f"/api/history/{eid}", headers=H).status_code == 200
    assert client.get(f"/api/history/{eid}", headers=H).status_code == 404
    assert client.delete("/api/history", headers=H).status_code == 400
    assert client.delete("/api/history?confirm=true", headers=H).json()["deleted"] == 1


def test_error_responses(client):
    r = client.post("/api/datasets/upload", headers=H, files={"file": ("x.csv", b"", "text/csv")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "empty_file"
    assert client.get("/api/datasets/nope", headers=H).status_code == 404
    r = client.post("/api/experiments/run", headers=H, json={"target": "y"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_failed"
    r = client.get("/api/history", headers={"X-Workspace-Id": "../../etc"})
    assert r.status_code == 400
    assert "Traceback" not in r.text


def test_workspace_isolation_over_http(client):
    ds = client.post("/api/datasets/upload", headers=H, files={"file": ("d.csv", to_csv_bytes(make_classification_df()), "text/csv")}).json()
    assert client.get(f"/api/datasets/{ds['id']}", headers={"X-Workspace-Id": "bob"}).status_code == 404
    assert client.get("/api/datasets", headers={"X-Workspace-Id": "bob"}).json() == []


def test_invalid_target_message(client):
    ds = client.post("/api/datasets/upload", headers=H, files={"file": ("d.csv", to_csv_bytes(make_classification_df()), "text/csv")}).json()
    r = client.put(f"/api/datasets/{ds['id']}/schema", headers=H, json={"target": "row_id"})
    assert r.json()["target_analysis"]["valid"] is False
    cfg = {"dataset_id": ds["id"], "target": "row_id", "issue": "missing", "remediation": {"method": "mean"}, "model": {"name": "knn"}}
    r = client.post("/api/experiments/run", headers=H, json=cfg)
    assert r.status_code == 400 and "identifier" in r.json()["error"]["message"]


def test_swagger_docs(client):
    assert client.get("/docs").status_code == 200
    assert "/api/experiments/run" in client.get("/openapi.json").json()["paths"]
