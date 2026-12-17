import { BookOpen, CheckCircle2, Cpu, FlaskConical, Server, ShieldCheck } from "lucide-react";
import { Link } from "react-router-dom";
import { Card } from "../components/ui";
import { useEngineStatus } from "../engine";

const MATRIX = [
  {
    issue: "Missing Values",
    injection: "Randomly removes 5% (Low), 10% (Medium), or 20% (High) of training feature cells (MCAR).",
    s1: "Median / Mode Statistical Imputation",
    s2: "KNN Imputation (k = 5, standardized features)",
  },
  {
    issue: "Outliers",
    injection: "Perturbs 5%, 10%, or 20% of training numeric cells to extreme values (mean ± 5σ).",
    s1: "IQR Capping / Winsorisation (1.5 × IQR fences)",
    s2: "Isolation Forest Anomaly Detection & Inlier Median Restoration",
  },
  {
    issue: "Duplicate Records",
    injection: "Replicates 5%, 10%, or 20% additional rows from sampled training observations (exact + near-duplicates).",
    s1: "Exact Duplicate Removal (drop exact copies, keep first)",
    s2: "Near-Duplicate & Similarity Consolidation (majority-label medoid)",
  },
  {
    issue: "Mislabeled Data",
    injection: "Flips target class labels on 5%, 10%, or 20% of training observations (test labels untouched).",
    s1: "Out-of-Fold Confidence Filtering (remove low-confidence disagreements)",
    s2: "Cross-Validated Label Correction (relabel high-confidence errors in place)",
  },
];

export default function Methodology() {
  const status = useEngineStatus();

  return (
    <div className="space-y-6">
      <div className="border-b border-line pb-5">
        <div className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-semibold text-sky-900">
          <BookOpen className="h-3.5 w-3.5" />
          Research Paper Methodology &amp; System Truth
        </div>
        <h1 className="mt-2.5 text-2xl sm:text-3xl font-semibold text-ink">
          Evaluating Data Quality Remediation for Machine Learning on Tabular Data
        </h1>
        <p className="mt-1.5 text-sm text-ink-2">
          Mannava Lohith Surya, Swathi Nelavalli, Karnati Jagadeesh Kumar, Kellampalli Tejdeep — Dept. of CSE (Data Science), RVR &amp; JC College of Engineering, Guntur.
        </p>
      </div>

      {/* Formal Pipeline Equations */}
      <Card className="card-pad space-y-4">
        <div className="eyebrow">Formal Experimental Framework (Section III)</div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="rounded-xl border border-line bg-line-2/50 p-4">
            <div className="text-xs font-semibold text-ink">1. Controlled Degradation</div>
            <div className="mt-2 font-mono text-sm text-navy">D_degraded = G(D_clean, Q, S)</div>
            <p className="mt-1.5 text-xs text-muted">
              Applied strictly to a copy of the training partition. Severity S ∈ &#123;Low (5%), Medium (10%), High (20%)&#125;.
            </p>
          </div>
          <div className="rounded-xl border border-line bg-line-2/50 p-4">
            <div className="text-xs font-semibold text-ink">2. Remediation Module</div>
            <div className="mt-2 font-mono text-sm text-navy">D_remediated = R(D_degraded, M)</div>
            <p className="mt-1.5 text-xs text-muted">
              Two strategies (M₁, M₂) fitted exclusively on D_degraded so zero test statistics leak into training.
            </p>
          </div>
          <div className="rounded-xl border border-line bg-line-2/50 p-4">
            <div className="text-xs font-semibold text-ink">3. Evaluation &amp; Statistical Test</div>
            <div className="mt-2 font-mono text-sm text-navy">ŷ = f_θ(D), α = 0.05</div>
            <p className="mt-1.5 text-xs text-muted">
              All 4 conditions evaluated on the byte-identical clean test split across 5 ML models &amp; 5 metrics with paired t-test and Wilcoxon signed-rank tests.
            </p>
          </div>
        </div>
      </Card>

      {/* 4 Issues x 2 Strategies Matrix */}
      <Card className="card-pad">
        <div className="mb-3">
          <div className="eyebrow">Four Data Quality Issues &amp; Eight Remediation Strategies</div>
          <h2 className="text-lg font-semibold mt-0.5">Exact Paper-Matched Controlled Experiment Matrix</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="table-clean">
            <thead>
              <tr>
                <th>Data Quality Issue (Q)</th>
                <th>Controlled Injection (Train Only)</th>
                <th>Strategy 1 (Baseline)</th>
                <th>Strategy 2 (Advanced)</th>
              </tr>
            </thead>
            <tbody>
              {MATRIX.map((r) => (
                <tr key={r.issue}>
                  <td className="font-semibold text-ink">{r.issue}</td>
                  <td className="text-xs text-ink-2">{r.injection}</td>
                  <td className="text-xs font-medium text-sky-800">{r.s1}</td>
                  <td className="text-xs font-medium text-emerald-800">{r.s2}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* 5 Models & 5 Metrics */}
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        <Card className="card-pad space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-ink">
            <Cpu className="h-4 w-4 text-sky-600" />
            Five Classification Algorithms
          </div>
          <ul className="space-y-2 text-xs text-ink-2">
            <li className="flex items-center gap-2"><CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" /> <strong>Logistic Regression</strong> (standardized linear classifier)</li>
            <li className="flex items-center gap-2"><CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" /> <strong>Decision Tree</strong> (CART, Gini impurity)</li>
            <li className="flex items-center gap-2"><CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" /> <strong>Random Forest</strong> (100-tree bagging ensemble)</li>
            <li className="flex items-center gap-2"><CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" /> <strong>Support Vector Machine (SVM)</strong> (RBF kernel, standardized)</li>
            <li className="flex items-center gap-2"><CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" /> <strong>XGBoost</strong> (real <code className="font-mono">xgboost.XGBClassifier</code>, histogram gradient boosting)</li>
          </ul>
        </Card>

        <Card className="card-pad space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-ink">
            <ShieldCheck className="h-4 w-4 text-sky-600" />
            Five Metrics &amp; Statistical Rigor
          </div>
          <ul className="space-y-2 text-xs text-ink-2">
            <li className="flex items-center gap-2"><CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" /> <strong>Accuracy, Precision, Recall, F1-score, ROC-AUC</strong> (binary &amp; multiclass supported)</li>
            <li className="flex items-center gap-2"><CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" /> <strong>Recovery %</strong> = (Remediated − Degraded) / (Clean − Degraded) × 100</li>
            <li className="flex items-center gap-2"><CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" /> <strong>Paired t-test &amp; Wilcoxon signed-rank</strong> at α = 0.05 over aligned (model, repeat) pairs</li>
            <li className="flex items-center gap-2"><CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" /> <strong>Zero leakage verification:</strong> test-row fingerprint asserted byte-identical across all 4 conditions</li>
          </ul>
        </Card>
      </div>

      {/* Honest Deployment Architecture */}
      <Card className="card-pad border-sky-200 bg-sky-50/40 space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-navy">
          <Server className="h-4 w-4 text-sky-700" />
          Honest Deployment Architecture (Current Runtime: {status.kind === "browser" ? "In-Browser Python (Pyodide)" : "FastAPI + SQLite Backend"})
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 text-xs text-ink-2">
          <div className="rounded-xl bg-surface border border-line p-4">
            <div className="font-semibold text-ink">1. Static Hosted Mode (Netlify — Browser-Only)</div>
            <p className="mt-1 leading-relaxed">
              No cloud backend server is deployed on Netlify. Instead, the exact same Python <code className="font-mono">dq4ml</code> engine (scikit-learn, XGBoost 2.1.4, pandas, scipy) runs locally inside your browser via Pyodide WebAssembly, and SQLite experiment history persists locally in browser IndexedDB.
            </p>
          </div>
          <div className="rounded-xl bg-surface border border-line p-4">
            <div className="font-semibold text-ink">2. Full-Stack Mode (Local / Self-Hosted FastAPI + SQLite)</div>
            <p className="mt-1 leading-relaxed">
              When run locally or on a Python host via <code className="font-mono">uvicorn app.main:app</code>, the React UI connects over HTTP to the FastAPI backend (<code className="font-mono">/api/experiments/study</code>, <code className="font-mono">/api/datasets/&#123;id&#125;/quality</code>, <code className="font-mono">/api/history</code>) backed by persistent SQLite storage on disk.
            </p>
          </div>
        </div>
        <div className="pt-1 flex flex-wrap gap-2">
          <Link to="/" className="btn-primary text-xs">
            <FlaskConical className="h-3.5 w-3.5" /> Open Controlled Experiments
          </Link>
          <Link to="/experiment/new" className="btn-secondary text-xs">
            Advanced Single-Model + SHAP Workbench
          </Link>
        </div>
      </Card>
    </div>
  );
}
