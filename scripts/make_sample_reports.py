"""Write the sample reports shown by the hosted dashboard (frontend/public/dashboard/samples).

Every report is produced by running dq4ml.quality on a public dataset in this repository. The
two "demo" reports start from the same data and apply an *injected, labelled* problem, so the
dashboard can show what a drift or a label-noise finding looks like.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from dq4ml.quality import analyze  # noqa: E402
import quality_benchmark as qb  # noqa: E402

OUT = ROOT / "frontend" / "public" / "dashboard" / "samples"
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("*.json"):
    old.unlink()
index = []


def add(slug, title, rep):
    (OUT / f"{slug}.json").write_text(rep.to_json(indent=None), encoding="utf-8")
    index.append({"file": f"{slug}.json", "title": title, "score": rep.score})
    print(f"{slug}: {rep.score} ({rep.grade})")


TITLES = {"adult_income": "Adult income (UCI, 10k rows)", "breast_cancer": "Breast cancer Wisconsin (UCI)",
          "wine_quality_red": "Red wine quality (UCI)", "credit_g": "German credit (OpenML 31)",
          "pima_diabetes": "Pima diabetes (OpenML 37)", "california_housing": "California housing (5k rows, regression)",
          "diabetes_progression": "Diabetes progression (regression)"}
for name in qb.ALL:
    df, tgt = qb.load(name)
    add(name, TITLES[name], analyze(df, tgt, name=name))

# demo 1: label noise injected into a clean-ish table (10% of labels flipped, seed 0)
df, tgt = qb.load("breast_cancer")
rng = np.random.default_rng(0)
noisy = df.copy()
flip = rng.choice(len(df), size=int(0.10 * len(df)), replace=False)
vals = noisy[tgt].astype(str).to_numpy().copy()
other = {a: b for a, b in zip(sorted(set(vals)), sorted(set(vals))[::-1])}
vals[flip] = [other[v] for v in vals[flip]]
noisy[tgt] = vals
add("demo_label_noise", "DEMO: breast cancer with 10% of labels flipped (injected)", analyze(noisy, tgt, name="breast_cancer + 10% flipped labels (demo)"))

# demo 2: a test split whose age and hours drifted (injected)
df, tgt = qb.load("adult_income")
df = df.drop_duplicates().reset_index(drop=True)
train, test = df.iloc[:6000].copy(), df.iloc[6000:].copy()
test["age"] = test["age"] + 8
test["hours_per_week"] = test["hours_per_week"] * 1.2
add("demo_drift", "DEMO: adult test split with injected drift (age +8, hours x1.2)", analyze(test, tgt, reference=train, name="adult test split vs train (demo, injected drift)"))

(OUT / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
