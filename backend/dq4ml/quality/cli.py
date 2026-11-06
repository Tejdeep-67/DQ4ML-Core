"""Command line: ``dq4ml check data.csv --target label --fail-under 80``.

Exit status: 0 = gate passed, 1 = gate failed (score or severity), 2 = could not run (bad
arguments, unreadable file, bad plugin).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from pathlib import Path

from .analyze import analyze
from .core import DQ4MLError, available_checks, load_plugin
from .io import load_table
from .report import Report, compare_reports, render_dashboard_html


def _csv(v: str | None) -> list[str]:
    return [x.strip() for x in v.split(",") if x.strip()] if v else []


def _load_config(path: str | None) -> dict:
    p = Path(path) if path else Path("dq4ml.toml")
    if not p.exists():
        if path:
            raise DQ4MLError(f"config file not found: {path}")
        return {}
    try:
        return tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise DQ4MLError(f"{p}: invalid TOML: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="dq4ml", description="Data quality checks for machine learning datasets.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="analyse a data file and write reports")
    c.add_argument("file")
    c.add_argument("--target", "-t", help="target (label) column; enables label, balance and leakage checks")
    c.add_argument("--task", choices=["classification", "regression"], help="override the inferred task type")
    c.add_argument("--reference", "-r", help="reference file (e.g. the training set) for drift checks")
    c.add_argument("--format", "-f", default="json", help="comma list of json,md,html (default json)")
    c.add_argument("--out", "-o", default="dq4ml-report", help="output directory (default dq4ml-report/)")
    c.add_argument("--name", help="dataset name shown in the report (default: file name)")
    c.add_argument("--fail-under", type=float, help="exit 1 if the overall score is below this")
    c.add_argument("--fail-on", choices=["error", "warning"], help="exit 1 if any issue of this severity or worse exists")
    c.add_argument("--plugin", "-p", action="append", default=[], help="plugin .py file or module (repeatable)")
    c.add_argument("--only", help="comma list: run only these checks")
    c.add_argument("--skip", help="comma list: skip these checks")
    c.add_argument("--fast", action="store_true", help="skip the model-based checks")
    c.add_argument("--max-rows", type=int, help="analyse a seeded random sample of at most this many rows")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--config", help="TOML config file (default ./dq4ml.toml if it exists)")
    c.add_argument("--github", action="store_true", help="emit GitHub Actions annotations and a step summary")
    c.add_argument("--quiet", "-q", action="store_true")

    sub.add_parser("list-checks", help="list the registered checks")

    r = sub.add_parser("render", help="turn a JSON report into HTML or Markdown")
    r.add_argument("report", nargs="+")
    r.add_argument("--output", "-o", required=True, help="output file (.html or .md)")

    cm = sub.add_parser("compare", help="compare two JSON reports (before after)")
    cm.add_argument("before")
    cm.add_argument("after")
    cm.add_argument("--max-drop", type=float, help="exit 1 if the score dropped by more than this")
    cm.add_argument("--json", action="store_true", help="print the comparison as JSON")
    return ap


def _cmd_check(a) -> int:
    cfg = _load_config(a.config).get("check", {})
    plugins = list(cfg.get("plugins", [])) + list(a.plugin)
    for spec in plugins:
        names = load_plugin(spec)
        if not a.quiet:
            print(f"plugin {spec}: registered {', '.join(names) if names else 'no new checks'}", file=sys.stderr)
    target = a.target or cfg.get("target")
    fail_under = a.fail_under if a.fail_under is not None else cfg.get("fail_under")
    fail_on = a.fail_on or cfg.get("fail_on")
    only = _csv(a.only) or cfg.get("only")
    skip = _csv(a.skip) + list(cfg.get("skip", []))
    params = _load_config(a.config).get("params", {})
    df = load_table(a.file)
    ref = load_table(a.reference) if a.reference else None
    name = a.name or Path(a.file).name
    rep = analyze(df, target, task=a.task or cfg.get("task"), reference=ref, checks=only or None, skip=skip, fast=a.fast or cfg.get("fast", False),
                  params=params, seed=a.seed, name=name, max_rows=a.max_rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in _csv(a.format):
        ext = {"json": "json", "md": "md", "markdown": "md", "html": "html"}.get(fmt)
        if not ext:
            raise DQ4MLError(f"unknown format {fmt!r}; use json, md, html")
        written.append(str(rep.save(out / f"report.{ext}")))
    why = rep.failures(fail_under=fail_under, fail_on=fail_on)
    if not a.quiet:
        c = rep.counts()
        print(f"{name}: score {rep.score} ({rep.grade}) - {c['error']} errors, {c['warning']} warnings, {c['info']} notes "
              f"in {rep.data['runtime_seconds']}s", file=sys.stderr)
        for k in rep.data["checks"]:
            if k["status"] == "failed":
                print(f"  check {k['name']} FAILED: {k['reason']}", file=sys.stderr)
        for w in written:
            print(f"  wrote {w}", file=sys.stderr)
    if a.github:
        for line in rep.github_annotations(file=a.file):
            print(line)
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as fh:
                fh.write(rep.to_markdown() + "\n")
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as fh:
                fh.write(f"score={rep.score}\ngrade={rep.grade}\nerrors={rep.counts()['error']}\nwarnings={rep.counts()['warning']}\n")
                fh.write(f"report_dir={out}\n")
    if why:
        print("FAILED: " + "; ".join(why), file=sys.stderr)
        return 1
    return 0


def _cmd_list(_a) -> int:
    for c in available_checks():
        flags = ", ".join(f for f, on in (("needs target", c.needs_target), ("needs reference", c.needs_reference), ("model-based", c.expensive)) if on)
        print(f"{c.name:26s} {c.dimension:14s} {c.description}" + (f"  [{flags}]" if flags else ""))
    return 0


def _cmd_render(a) -> int:
    reps = [Report.load(p) for p in a.report]
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() in (".html", ".htm"):
        out.write_text(render_dashboard_html([r.data for r in reps]), encoding="utf-8")
    elif out.suffix.lower() in (".md", ".markdown"):
        out.write_text("\n".join(r.to_markdown() for r in reps), encoding="utf-8")
    else:
        raise DQ4MLError("output must end in .html or .md")
    print(f"wrote {out}", file=sys.stderr)
    return 0


def _cmd_compare(a) -> int:
    diff = compare_reports(Report.load(a.before), Report.load(a.after))
    if a.json:
        print(json.dumps(diff, indent=2))
    else:
        d = diff["score_delta"]
        print(f"score {diff['score_before']} -> {diff['score_after']}" + ("" if d is None else f" ({d:+.2f})"))
        for k in ("new_issues", "fixed_issues", "worse_issues"):
            print(f"{k.replace('_', ' ')}: {len(diff[k])}")
            for i in diff[k][:10]:
                print(f"  [{i['severity']}] {i['check']} {i['column'] or ''}: {i['message']}")
    if a.max_drop is not None and diff["score_delta"] is not None and diff["score_delta"] < -a.max_drop:
        print(f"FAILED: score dropped by {-diff['score_delta']:.2f} (allowed {a.max_drop:g})", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    try:
        return {"check": _cmd_check, "list-checks": _cmd_list, "render": _cmd_render, "compare": _cmd_compare}[a.cmd](a)
    except DQ4MLError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
