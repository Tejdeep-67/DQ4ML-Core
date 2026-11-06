"""Browser test of the dashboard in real Chromium (needs `pip install playwright` + a Chromium).

    python scripts/test_dashboard.py [--base http://localhost:4180/dashboard/] [--shots DIR]

Without --base it renders an HTML report produced by the CLI (file://) and also checks the static
page by loading two reports through the file input.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--base")
ap.add_argument("--shots", default=str(Path(tempfile.gettempdir()) / "dq4ml-dashboard-shots"))
a = ap.parse_args()
shots = Path(a.shots)
shots.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp())
env = {"PYTHONPATH": str(ROOT / "backend"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
py = sys.executable
for name, tgt in (("adult_income_10k", "income"), ("breast_cancer_wisconsin", "diagnosis")):
    subprocess.run([py, "-m", "dq4ml.quality", "check", str(ROOT / "data/samples" / f"{name}.csv"), "-t", tgt, "-f", "json,html",
                    "-o", str(work / name), "-q"], check=True, env=env)
ok = []
errors = []


def check(cond, msg):
    ok.append(msg) if cond else errors.append("FAILED: " + msg)


with sync_playwright() as p:
    b = p.chromium.launch()
    # 1. the HTML report written by the CLI is a complete, offline page
    for label, vp in (("desktop", {"width": 1280, "height": 900}), ("phone", {"width": 390, "height": 844})):
        pg = b.new_page(viewport=vp)
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None)
        reqs = []
        pg.on("request", lambda r: reqs.append(r.url) if not r.url.startswith(("file:", "data:")) else None)
        pg.goto((work / "adult_income_10k" / "report.html").as_uri())
        pg.wait_for_selector("svg.ring")
        score = json.loads((work / "adult_income_10k" / "report.json").read_text())["score"]["overall"]
        check((pg.locator("svg.ring text").first.text_content() or "").startswith(str(round(score))), f"{label}: ring shows the score {round(score)}")
        check(pg.locator("details.issue").count() >= 3, f"{label}: issues are listed")
        check(not reqs, f"{label}: report page makes no network requests ({reqs[:2]})")
        check(pg.evaluate("document.documentElement.scrollWidth") <= vp["width"], f"{label}: no horizontal overflow")
        pg.get_by_role("button", name="Warnings").click()
        n_warn = pg.locator("details.issue").count()
        check(n_warn > 0 and all("warning" in c for c in pg.eval_on_selector_all("details.issue", "els => els.map(e => e.className)")), f"{label}: severity filter")
        pg.locator("details.issue summary").first.click()
        check(pg.locator("details.issue[open] .kv").count() >= 1, f"{label}: issue details open")
        pg.get_by_role("tab", name="Columns").click()
        check(pg.locator("table tbody tr").count() == 15, f"{label}: all 15 columns listed")
        pg.get_by_role("tab", name="Checks").click()
        check(pg.locator("table tbody tr").count() >= 12, f"{label}: checks table")
        pg.screenshot(path=str(shots / f"report-{label}.png"), full_page=True)
        pg.close()
    # 2. the static dashboard: drop two reports in, switch and compare
    url = a.base or (ROOT / "backend/dq4ml/quality/assets/dashboard.html").as_uri()
    pg = b.new_page(viewport={"width": 1280, "height": 900})
    pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    pg.goto(url)
    pg.wait_for_selector("#open")
    if a.base:
        pg.wait_for_selector("svg.ring")          # first sample loads by itself on the hosted page
        check(pg.locator("#samples option").count() >= 5, "hosted page offers sample reports")
    else:
        check(pg.locator("#drop").count() == 1, "empty state shows the drop zone")
    pg.set_input_files("#file", [str(work / "adult_income_10k" / "report.json"), str(work / "breast_cancer_wisconsin" / "report.json")])
    pg.wait_for_selector("svg.ring")
    check(pg.locator("#picker option").count() >= 2, "picker lists the loaded reports")
    pg.get_by_role("tab", name="Compare").click()
    check("Score" in pg.inner_text("#app"), "compare tab renders a comparison")
    pg.screenshot(path=str(shots / "compare.png"), full_page=True)
    bad = work / "bad.json"
    bad.write_text('{"hello": 1}')
    pg.set_input_files("#file", [str(bad)])
    check(pg.locator(".err-banner").count() == 1, "an invalid file shows a clear error")
    pg.close()
    b.close()

print("\n".join("ok   " + m for m in ok))
if errors:
    print("\n".join(errors))
    sys.exit(1)
print(f"{len(ok)} checks passed; screenshots in {shots}")
