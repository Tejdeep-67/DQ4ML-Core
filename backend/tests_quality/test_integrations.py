import json
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pandas as pd
import pytest

import dq4ml.quality as dq
from dq4ml.quality import Issue, analyze, check, load_plugin, unregister
from dq4ml.quality.core import DQ4MLError, REGISTRY
from dq4ml.quality.cli import main as cli_main
from dq4ml.quality.sklearn import DataQualityError, DataQualityGate, DataQualityWarning


# ------------------------------------------------------------------ plugins
def test_function_plugin_registers_runs_and_scores(clean_df):
    @check("negative_b", dimension="validity", description="b must be positive in this domain")
    def negative_b(ctx):
        bad = (ctx.df["b"] < -50).to_numpy()
        if bad.any():
            return Issue("negative_b", "validity", "error", f"{bad.sum()} negative b", column="b", count=int(bad.sum()),
                         fraction=bad.mean(), penalty=0.5, rows=list(np.flatnonzero(bad)))
    try:
        df = clean_df.copy()
        df.loc[:9, "b"] = -100.0
        rep = analyze(df, "label", checks=["negative_b"])
        assert rep.issues[0]["check"] == "negative_b" and rep.issues[0]["count"] == 10
        assert rep.dimensions["validity"] == 50.0
        assert "negative_b" in [c.name for c in dq.available_checks()]
    finally:
        unregister("negative_b")


def test_class_plugin_with_needs_target_and_duplicate_name_rejected(clean_df):
    @check("always_note", dimension="custom")
    class AlwaysNote(dq.Check):
        needs_target = True

        def run(self, ctx):
            return [Issue("always_note", "custom", "info", f"target is {ctx.target}", penalty=0.0)]
    try:
        assert analyze(clean_df, "label", checks=["always_note"]).issues[0]["message"] == "target is label"
        skipped = {c["name"]: c for c in analyze(clean_df, None, checks=["always_note"]).data["checks"]}["always_note"]
        assert skipped["status"] == "skipped" and skipped["reason"] == "needs a target column"
        with pytest.raises(DQ4MLError):
            check("always_note")(lambda ctx: None)
    finally:
        unregister("always_note")


def test_plugin_file_and_failing_plugin_is_contained(tmp_path, clean_df):
    f = tmp_path / "myplugin.py"
    f.write_text(textwrap.dedent("""
        from dq4ml.quality import check, Issue
        @check("boom", dimension="custom")
        def boom(ctx):
            raise RuntimeError("plugin bug")
        @check("ok_plugin", dimension="custom")
        def ok_plugin(ctx):
            return Issue("ok_plugin", "custom", "warning", "hello from a plugin", penalty=0.2)
    """))
    try:
        assert sorted(load_plugin(str(f))) == ["boom", "ok_plugin"]
        rep = analyze(clean_df, "label", checks=["boom", "ok_plugin"])
        st = {c["name"]: c for c in rep.data["checks"]}
        assert st["boom"]["status"] == "failed" and "plugin bug" in st["boom"]["reason"]
        assert st["ok_plugin"]["status"] == "ran" and rep.dimensions["custom"] == 80.0
        with pytest.raises(RuntimeError):
            analyze(clean_df, "label", checks=["boom"], strict=True)
    finally:
        unregister("boom"); unregister("ok_plugin")


def test_bad_plugin_paths_raise_clear_errors(tmp_path):
    with pytest.raises(DQ4MLError, match="not found"):
        load_plugin(str(tmp_path / "nope.py"))
    bad = tmp_path / "bad.py"
    bad.write_text("raise ValueError('nope')")
    with pytest.raises(DQ4MLError, match="ValueError"):
        load_plugin(str(bad))
    with pytest.raises(DQ4MLError):
        load_plugin("definitely_not_a_module_xyz")


def test_check_name_validation():
    with pytest.raises(DQ4MLError):
        check("Bad Name!")(lambda ctx: None)
    with pytest.raises(DQ4MLError):
        check("fine_name", dimension="not_a_dimension")(lambda ctx: None)


# ------------------------------------------------------------------ pandas accessor
def test_pandas_accessor(clean_df, tmp_path):
    rep = clean_df.dq.check(target="label", fast=True)
    assert rep.score is not None
    out = tmp_path / "r.html"
    clean_df.dq.report(out, target="label", fast=True)
    html = out.read_text()
    assert html.startswith("<!doctype html>") and "dq4ml.report/1" in html
    d = clean_df.iloc[500:].copy()
    d["a"] += 3
    assert clean_df.iloc[:500].dq.drift(clean_df.iloc[500:]).dimensions["drift"] > 80
    assert d.dq.drift(clean_df.iloc[:500]).dimensions["drift"] < 60


# ------------------------------------------------------------------ scikit-learn
def test_gate_passes_clean_data_in_pipeline_and_is_transparent(clean_df):
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline

    X, y = clean_df[["a", "b", "c"]], clean_df["label"]
    pipe = make_pipeline(DataQualityGate(fail_under=60, fast=True), LogisticRegression(max_iter=300))
    pipe.fit(X, y)
    gate = pipe[0]
    assert gate.report_.score >= 60 and (gate.transform(X) is X)
    clone(pipe)  # estimator contract
    assert cross_val_score(pipe, X, y, cv=3).mean() > 0.8


def test_gate_raises_with_report_on_bad_training_data(clean_df):
    bad = clean_df.copy()
    bad["leak"] = bad["label"] * 2.0
    gate = DataQualityGate(fail_on="error", on_fail="raise")
    with pytest.raises(DataQualityError) as e:
        gate.fit(bad.drop(columns="label"), bad["label"])
    assert any(i["column"] == "leak" for i in e.value.report.issues)
    with pytest.warns(DataQualityWarning):
        DataQualityGate(fail_on="error", on_fail="warn").fit(bad.drop(columns="label"), bad["label"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DataQualityGate(fail_on="error", on_fail="ignore").fit(bad.drop(columns="label"), bad["label"])


def test_gate_warns_on_drifted_batch_and_accepts_numpy(clean_df):
    X, y = clean_df[["a", "b", "c"]], clean_df["label"]
    gate = DataQualityGate(on_fail="warn", fast=True).fit(X.iloc[:800], y.iloc[:800])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gate.transform(X.iloc[800:])
    shifted = X.iloc[800:].copy()
    shifted["b"] += 6
    with pytest.warns(DataQualityWarning, match="drift"):
        gate.transform(shifted)
    g2 = DataQualityGate(fast=True).fit(X.to_numpy(), y.to_numpy())
    assert list(g2.get_feature_names_out()) == ["x0", "x1", "x2"]


# ------------------------------------------------------------------ CLI
@pytest.fixture
def csv_file(clean_df, tmp_path):
    p = tmp_path / "data.csv"
    clean_df.to_csv(p, index=False)
    return p


def test_cli_check_writes_all_formats_and_exit_codes(csv_file, tmp_path, capsys):
    out = tmp_path / "out"
    assert cli_main(["check", str(csv_file), "-t", "label", "-f", "json,md,html", "-o", str(out), "--fast", "-q"]) == 0
    data = json.loads((out / "report.json").read_text())
    assert data["schema"] == "dq4ml.report/1" and data["dataset"]["name"] == "data.csv"
    assert "Data quality report" in (out / "report.md").read_text()
    assert "<script>" in (out / "report.html").read_text()
    assert cli_main(["check", str(csv_file), "-t", "label", "--fast", "-q", "-o", str(out), "--fail-under", "101"]) == 1
    assert cli_main(["check", str(tmp_path / "missing.csv"), "-q"]) == 2
    assert cli_main(["check", str(csv_file), "-t", "no_such_column", "-q"]) == 2


def test_cli_fail_on_severity_and_github_annotations(tmp_path, clean_df, capsys, monkeypatch):
    df = clean_df.copy()
    df.loc[:400, "a"] = np.nan  # ~27% missing in one column -> warning
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    summary = tmp_path / "summary.md"
    gh_out = tmp_path / "gh_out.txt"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    code = cli_main(["check", str(p), "-t", "label", "--fast", "-q", "-o", str(tmp_path / "o"), "--fail-on", "warning", "--github"])
    assert code == 1
    captured = capsys.readouterr().out
    assert "::warning file=" in captured and "missing_values" in captured
    assert "Data quality report" in summary.read_text()
    assert "score=" in gh_out.read_text()


def test_cli_config_file_plugin_and_reference(tmp_path, clean_df, monkeypatch):
    train, test = clean_df.iloc[:900], clean_df.iloc[900:].copy()
    test["b"] += 5
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    (tmp_path / "plug.py").write_text(textwrap.dedent("""
        from dq4ml.quality import check, Issue
        @check("cfg_plugin", dimension="custom")
        def cfg_plugin(ctx):
            return Issue("cfg_plugin", "custom", "info", "plugin ran", penalty=0)
    """))
    (tmp_path / "dq4ml.toml").write_text('[check]\ntarget = "label"\nfast = true\nplugins = ["plug.py"]\nfail_under = 99\n\n[params.outliers]\niqr_k = 5.0\n')
    monkeypatch.chdir(tmp_path)
    try:
        code = cli_main(["check", "test.csv", "-r", "train.csv", "-o", "o", "-q"])
        data = json.loads((tmp_path / "o" / "report.json").read_text())
        assert code == 1   # fail_under = 99 from the config file; drifted data scores lower
        assert data["dataset"]["target"] == "label"
        assert any(i["check"] == "drift" and i["column"] == "b" for i in data["issues"])
        assert any(i["check"] == "cfg_plugin" for i in data["issues"])
    finally:
        unregister("cfg_plugin")


def test_cli_render_compare_and_list(tmp_path, csv_file, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    cli_main(["check", str(csv_file), "-t", "label", "--fast", "-q", "-o", str(a)])
    df = pd.read_csv(csv_file)
    df.loc[:300, "a"] = np.nan
    df.to_csv(tmp_path / "worse.csv", index=False)
    cli_main(["check", str(tmp_path / "worse.csv"), "-t", "label", "--fast", "-q", "-o", str(b)])
    assert cli_main(["compare", str(a / "report.json"), str(b / "report.json"), "--max-drop", "1"]) == 1
    assert cli_main(["compare", str(b / "report.json"), str(a / "report.json"), "--max-drop", "1"]) == 0
    out = capsys.readouterr().out
    assert "new issues" in out and "missing_values" in out
    html = tmp_path / "both.html"
    assert cli_main(["render", str(a / "report.json"), str(b / "report.json"), "-o", str(html)]) == 0
    assert html.read_text().count("dq4ml.report/1") >= 2
    assert cli_main(["list-checks"]) == 0
    assert "label_errors" in capsys.readouterr().out


def test_module_entry_point_runs(csv_file, tmp_path):
    r = subprocess.run([sys.executable, "-m", "dq4ml.quality", "check", str(csv_file), "-t", "label", "--fast", "-q", "-o", str(tmp_path / "x")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "x" / "report.json").exists()


def test_html_embedding_is_injection_safe(tmp_path):
    df = pd.DataFrame({"x</script><img src=x onerror=alert(1)>": np.arange(60.0), "y": np.arange(60) % 2})
    rep = analyze(df, "y", name="</script><b>evil</b>", fast=True)
    html = rep.to_html()
    assert "</script><img" not in html and "</script><b>" not in html


def test_hosted_dashboard_copy_is_in_sync_with_the_packaged_page():
    from pathlib import Path
    repo = Path(__file__).resolve().parents[2]
    hosted = repo / "frontend" / "public" / "dashboard" / "index.html"
    if not hosted.exists():
        pytest.skip("frontend/ not present")
    packaged = repo / "backend" / "dq4ml" / "quality" / "assets" / "dashboard.html"
    assert hosted.read_text() == packaged.read_text(), "run `npm run dashboard` in frontend/ to refresh the hosted copy"
    idx = json.loads((repo / "frontend" / "public" / "dashboard" / "samples" / "index.json").read_text())
    for s in idx:
        rep = json.loads((hosted.parent / "samples" / s["file"]).read_text())
        assert rep["schema"] == "dq4ml.report/1"


def test_loading_the_same_plugin_file_twice_is_harmless(tmp_path):
    f = tmp_path / "twice.py"
    f.write_text("from dq4ml.quality import check\n@check('twice_check', dimension='custom')\ndef twice_check(ctx):\n    return []\n")
    try:
        assert load_plugin(str(f)) == ["twice_check"]
        assert load_plugin(str(f)) == []
    finally:
        unregister("twice_check")
