"""Runs the shell step of action.yml exactly as written (env vars from the inputs) against the CLI, with
GITHUB_OUTPUT / GITHUB_STEP_SUMMARY pointing at temp files, and checks the outputs and exit behaviour.
This is a local simulation: it proves the step's bash and the CLI contract, not that GitHub accepts the workflow.

    python scripts/test_action_step.py          (needs `pip install pyyaml`; dq4ml must be installed or backend/ importable)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = yaml.safe_load((ROOT / "action.yml").read_text())
steps = spec["runs"]["steps"]
run_step = next(s for s in steps if s.get("id") == "check")
assert spec["runs"]["using"] == "composite"
for out in spec["outputs"].values():
    assert "steps.check.outputs" in out["value"] or "inputs." in out["value"], out
assert any("exit_code" in str(s.get("if", "")) for s in steps), "gate step missing"
script = run_step["run"]
env_map = run_step["env"]                     # name -> "${{ inputs.xxx }}"
inputs = {k: v.get("default", "") for k, v in spec["inputs"].items()}


def run(**over):
    vals = {**inputs, **{k.replace("_", "-"): v for k, v in over.items()}}
    d = Path(tempfile.mkdtemp())
    env = dict(os.environ, GITHUB_OUTPUT=str(d / "out.txt"), GITHUB_STEP_SUMMARY=str(d / "sum.md"),
               PYTHONPATH=str(ROOT / "backend"), PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    (d / "out.txt").write_text("")
    # provide a `dq4ml` command on PATH that is the module entry point
    shim = d / "dq4ml"
    shim.write_text(f"#!/bin/sh\nexec {sys.executable} -m dq4ml.quality \"$@\"\n")
    shim.chmod(0o755)
    env["PATH"] = f"{d}:{env['PATH']}"
    for name, expr in env_map.items():
        key = expr.split("inputs.")[1].split("}}")[0].strip()
        env[name] = str(vals[key]).replace("${{ github.action_path }}", str(ROOT))
    env["IN_DIR"] = str(d / "report")
    r = subprocess.run(["bash", "-eo", "pipefail", "-c", script], cwd=ROOT, env=env, capture_output=True, text=True)
    outs = dict(line.split("=", 1) for line in (d / "out.txt").read_text().splitlines() if "=" in line)
    return r, outs, d


fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


r, o, d = run(file="data/samples/breast_cancer_wisconsin.csv", target="diagnosis", fail_under="85")
check(r.returncode == 0 and o.get("exit_code") == "0", "passing gate: step exits 0, exit_code=0")
check(float(o["score"]) >= 85 and o["grade"] in "AB", f"outputs score={o.get('score')} grade={o.get('grade')}")
check((d / "report" / "report.json").exists() and (d / "report" / "report.html").exists() and (d / "report" / "report.md").exists(), "json, html and md reports written")
check("Data quality report" in (d / "sum.md").read_text(), "job summary written")
check("::warning" in r.stdout or "::notice" in r.stdout, "annotations printed")

r, o, d = run(file="data/samples/wine_quality_red.csv", target="quality", fail_under="95", fail_on="error", fast="true")
check(r.returncode == 0 and o.get("exit_code") == "1", "failing gate: step itself exits 0 (so the artifact upload runs), exit_code=1 for the final step")
check("::error" in r.stdout, "error annotations printed")

r, o, d = run(file="data/samples/does_not_exist.csv")
check(o.get("exit_code") == "2", "missing file: exit_code=2")

r, o, d = run(file="data/samples/breast_cancer_wisconsin.csv", target="diagnosis", plugin="docs/examples/my_checks.py, docs/examples/my_checks.py", skip="redundant_features", fast="true")
check(o.get("exit_code") == "0", "comma-separated plugin list (same file twice) is accepted")
r, o, d = run(file="data/samples/breast_cancer_wisconsin.csv", target="diagnosis", plugin="docs/examples/my_checks.py", skip="redundant_features", fast="true")
check(o.get("exit_code") == "0", "plugin file + skip accepted")
print("\nall action-step checks passed" if not fails else f"\n{len(fails)} FAILED")
sys.exit(1 if fails else 0)
