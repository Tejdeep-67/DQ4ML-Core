"""Spec 21.1 (CSV upload) and 21.20 (error handling for bad files)."""
import os

import pandas as pd
import pytest

from dq4ml.csvio import read_upload
from dq4ml.errors import DQError
from dq4ml.limits import Limits

from .conftest import to_csv_bytes


def test_upload_valid_csv(service, cls_df):
    data = to_csv_bytes(cls_df)
    ds = service.upload("ws", "my data.csv", data)
    assert ds["rows"] == len(cls_df) and ds["columns"] == cls_df.shape[1]
    roles = {c["name"]: c["role"] for c in ds["schema"]}
    types = {c["name"]: c["type"] for c in ds["schema"]}
    assert roles["row_id"] == "identifier"
    assert roles["const"] == "constant"
    assert types["color"] == "categorical" and types["x1"] == "numeric"


def test_semicolon_and_latin1(cls_df):
    df = cls_df.copy()
    df["color"] = df["color"].replace({"red": "rouge \u00e9"})
    df, info = read_upload(to_csv_bytes(df, sep=";", encoding="latin-1"), "x.csv")
    assert info["delimiter"] == ";"
    assert info["encoding"] in ("cp1252", "latin-1")
    assert "rouge \u00e9" in set(df["color"])


@pytest.mark.parametrize("data,name,code", [
    (b"", "a.csv", "empty_file"),
    (b"a,b\n", "a.csv", "too_few_rows"),
    (b"\x00\x01\x02binary", "a.csv", "bad_file_type"),
    (b"a,b\n1,2\n", "a.xlsx", "bad_file_type"),
    (b"only_one_column\n" + b"1\n" * 50, "a.csv", "too_few_columns"),
    (b"a,b\n" + b"1,2\n" * 30 + b"1,2,3,4,5\n" + b"1,2\n" * 5, "a.csv", "malformed_csv"),
])
def test_bad_files_rejected(data, name, code):
    with pytest.raises(DQError) as e:
        read_upload(data, name)
    assert e.value.code == code


def test_size_limit():
    lim = Limits(max_upload_bytes=100)
    with pytest.raises(DQError) as e:
        read_upload(b"a,b\n" + b"1,2\n" * 100, "a.csv", lim)
    assert e.value.code == "file_too_large"


def test_duplicate_and_blank_headers():
    data = b"a,a,,b\n" + b"1,2,3,4\n" * 30
    df, _ = read_upload(data, "d.csv")
    assert list(df.columns) == ["a", "a.1", "column_3", "b"]  # duplicates de-duplicated, blank named


def test_original_file_is_never_modified(service, cls_df, tmp_path):
    data = to_csv_bytes(cls_df)
    ds = service.upload("ws", "c.csv", data)
    row = service.store.get_dataset("ws", ds["id"])
    path = os.path.join(service.store.data_dir, row.stored_path)
    with open(path, "rb") as fh:
        assert fh.read() == data
    assert not os.access(path, os.W_OK) or os.geteuid() == 0  # stored read-only
    service.update_schema("ws", ds["id"], {"x3": {"role": "excluded"}}, "label")
    service.run("ws", {"dataset_id": ds["id"], "target": "label", "issue": "missing", "remediation": {"method": "mean"},
                       "model": {"name": "decision_tree"}, "explain": {"enabled": False}})
    with open(path, "rb") as fh:
        assert fh.read() == data
