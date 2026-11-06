"""The report object: one findings list, one score, four renderings (dict/JSON, Markdown,
self-contained HTML dashboard, GitHub step summary)."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

from ..utils import jsonsafe
from .core import DQ4MLError, SEVERITIES, SEVERITY_RANK
from .scoring import grade

SCHEMA = "dq4ml.report/1"


class Report:
    def __init__(self, data: dict):
        if data.get("schema") != SCHEMA:
            raise DQ4MLError(f"not a {SCHEMA} report (schema = {data.get('schema')!r})")
        self.data = data

    # -- access ---------------------------------------------------------------------
    @property
    def score(self) -> float | None:
        return self.data["score"]["overall"]

    @property
    def grade(self) -> str:
        return self.data["score"]["grade"]

    @property
    def dimensions(self) -> dict:
        return self.data["score"]["dimensions"]

    @property
    def issues(self) -> list[dict]:
        return self.data["issues"]

    def by_severity(self, severity: str) -> list[dict]:
        return [i for i in self.issues if i["severity"] == severity]

    def worst_severity(self) -> str | None:
        if not self.issues:
            return None
        return max((i["severity"] for i in self.issues), key=lambda s: SEVERITY_RANK[s])

    def counts(self) -> dict[str, int]:
        return {s: len(self.by_severity(s)) for s in SEVERITIES}

    def failures(self, *, fail_under: float | None = None, fail_on: str | None = None) -> list[str]:
        """Reasons the quality gate fails (empty list = passes)."""
        why: list[str] = []
        if fail_under is not None and self.score is not None and self.score < fail_under:
            why.append(f"quality score {self.score:.1f} is below the required {fail_under:g}")
        if fail_on:
            if fail_on not in SEVERITIES:
                raise DQ4MLError(f"fail_on must be one of {SEVERITIES}")
            bad = [i for i in self.issues if SEVERITY_RANK[i["severity"]] >= SEVERITY_RANK[fail_on]]
            if bad:
                why.append(f"{len(bad)} issue(s) with severity '{fail_on}' or worse")
        return why

    # -- renderings -----------------------------------------------------------------
    def to_dict(self) -> dict:
        return self.data

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(jsonsafe(self.data), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        suffix = p.suffix.lower()
        if suffix in (".html", ".htm"):
            p.write_text(self.to_html(), encoding="utf-8")
        elif suffix in (".md", ".markdown"):
            p.write_text(self.to_markdown(), encoding="utf-8")
        else:
            p.write_text(self.to_json(), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Report":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_markdown(self, max_issues: int = 25) -> str:
        d = self.data
        ds = d["dataset"]
        sc = d["score"]
        lines = [f"## Data quality report: {ds['name']}", ""]
        score = "n/a" if sc["overall"] is None else f"{sc['overall']:.1f} / 100 (grade {sc['grade']})"
        lines += [f"**Quality score: {score}** - {ds['rows']:,} rows x {ds['columns']} columns"
                  + (f", target `{ds['target']}` ({ds['task']})" if ds.get("target") else ""), ""]
        c = self.counts()
        lines += [f"{c['error']} errors, {c['warning']} warnings, {c['info']} notes", ""]
        lines += ["| Dimension | Score |", "|---|---|"]
        for dim, v in sc["dimensions"].items():
            if v is not None:
                lines.append(f"| {dim.replace('_', ' ')} | {v:.1f} |")
        lines.append("")
        shown = [i for i in self.issues if i["severity"] != "info"]
        shown.sort(key=lambda i: (-SEVERITY_RANK[i["severity"]], -i["penalty"]))
        if shown:
            lines += ["| Severity | Check | Column | Finding |", "|---|---|---|---|"]
            for i in shown[:max_issues]:
                msg = i["message"].replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {i['severity']} | {i['check']} | {i['column'] or ''} | {msg} |")
            if len(shown) > max_issues:
                lines.append(f"\n...and {len(shown) - max_issues} more in the full report.")
        else:
            lines.append("No warnings or errors.")
        skipped = [k for k in d["checks"] if k["status"] != "ran"]
        if skipped:
            lines += ["", "Not run: " + "; ".join(f"`{k['name']}` ({k['reason']})" for k in skipped)]
        return "\n".join(lines) + "\n"

    def to_html(self) -> str:
        return render_dashboard_html([self.data])

    def github_annotations(self, file: str | None = None) -> list[str]:
        """Workflow commands (::error / ::warning / ::notice) for the GitHub Actions log."""
        out = []
        level = {"error": "error", "warning": "warning", "info": "notice"}
        for i in self.issues:
            if i["severity"] == "info" and not i.get("column") and not i.get("count"):
                continue
            title = f"dq4ml {i['check']}" + (f" [{i['column']}]" if i["column"] else "")
            msg = i["message"].replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            f = f" file={file}," if file else " "
            out.append(f"::{level[i['severity']]}{f}title={title}::{msg}")
        return out

    def __repr__(self) -> str:
        c = self.counts()
        return f"<Report {self.data['dataset']['name']!r} score={self.score} grade={self.grade} errors={c['error']} warnings={c['warning']}>"


def dashboard_template() -> str:
    return (resources.files("dq4ml.quality") / "assets" / "dashboard.html").read_text(encoding="utf-8")


def render_dashboard_html(reports: list[dict]) -> str:
    """The standalone dashboard page with the given report(s) embedded. The page is the same
    single file that is deployed as the static dashboard; embedding only fills in its data slot."""
    page = dashboard_template()
    payload = json.dumps(jsonsafe(reports), ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\!--")
    marker = "/*__DQ4ML_EMBEDDED__*/null"
    if marker not in page:
        raise DQ4MLError("dashboard template is missing its data slot")
    return page.replace(marker, payload, 1)


def compare_reports(a: "Report | dict", b: "Report | dict") -> dict:
    """Score and issue differences between two reports (``a`` = before, ``b`` = after)."""
    a = a.data if isinstance(a, Report) else a
    b = b.data if isinstance(b, Report) else b

    def key(i):
        return (i["check"], i["column"], i["details"].get("kind") if isinstance(i.get("details"), dict) else None)

    ka = {key(i): i for i in a["issues"] if i["severity"] != "info"}
    kb = {key(i): i for i in b["issues"] if i["severity"] != "info"}
    new = [kb[k] for k in kb if k not in ka]
    fixed = [ka[k] for k in ka if k not in kb]
    worse = [kb[k] for k in kb if k in ka and SEVERITY_RANK[kb[k]["severity"]] > SEVERITY_RANK[ka[k]["severity"]]]
    dims = {}
    for dim in b["score"]["dimensions"]:
        x, y = a["score"]["dimensions"].get(dim), b["score"]["dimensions"][dim]
        dims[dim] = None if x is None or y is None else round(y - x, 2)
    sa, sb = a["score"]["overall"], b["score"]["overall"]
    return {"score_before": sa, "score_after": sb,
            "score_delta": None if sa is None or sb is None else round(sb - sa, 2),
            "dimension_deltas": dims, "new_issues": new, "fixed_issues": fixed, "worse_issues": worse}
