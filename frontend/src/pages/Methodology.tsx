import { PageHeader } from "../components/ui";
import { useEngineStatus } from "../engine";
import { useMeta } from "../lib/meta";

function Section({ id, title, children }: { id: string; title: string; children: React.ReactNode }) {
  return (
    <section id={id} className="scroll-mt-24 border-t border-line pt-8">
      <h2 className="mb-3 text-xl font-semibold">{title}</h2>
      <div className="space-y-3 text-[15px] leading-relaxed text-ink-2">{children}</div>
    </section>
  );
}

function Formula({ children }: { children: React.ReactNode }) {
  return <div className="my-3 overflow-x-auto rounded-lg border border-line bg-surface px-4 py-3 font-mono text-[13px] text-ink">{children}</div>;
}

export default function Methodology() {
  const { meta } = useMeta();
  const status = useEngineStatus();
  const toc = [
    ["protocol", "Experimental protocol"], ["corruption", "Controlled corruption"], ["remediation", "Remediation"], ["models", "Models and metrics"],
    ["recovery", "Recovery"], ["statistics", "Statistical analysis"], ["shap", "SHAP explanations"], ["engines", "Where the computation runs"],
    ["limitations", "Limitations"], ["references", "References"],
  ];
  return (
    <div className="grid gap-10 lg:grid-cols-[200px_1fr]">
      <aside className="hidden lg:block">
        <nav className="sticky top-24 space-y-1 text-[13px]">
          {toc.map(([id, t]) => <a key={id} href={`#${id}`} className="block rounded px-2 py-1 text-ink-2 hover:bg-surface hover:text-ink">{t}</a>)}
        </nav>
      </aside>
      <article className="min-w-0 max-w-3xl">
        <PageHeader eyebrow="Methodology" title="How DQ4ML-Core measures the effect of data quality">
          The platform answers one question under controlled conditions: for a given dataset and model, how much predictive
          performance does a specific data quality problem cost, and how much of that loss does a remediation technique recover?
        </PageHeader>

        <Section id="protocol" title="Experimental protocol">
          <p>Each experiment trains the same model three times and evaluates the three models on the same clean test rows:</p>
          <ol className="list-decimal space-y-1 pl-5">
            <li><b className="text-base">Baseline</b> — trained on the clean training partition.</li>
            <li><b className="text-corr">Corrupted</b> — trained on a copy of the training partition with the injected issue, untreated (missing cells receive a naive placeholder only so that models can be fitted).</li>
            <li><b className="text-rem">Remediated</b> — trained on the corrupted copy after the chosen remediation technique.</li>
          </ol>
          <p>The order of operations is fixed so that nothing from the test partition leaks into training:</p>
          <ol className="list-decimal space-y-1 pl-5">
            <li>Rows with a missing target are removed; identifier and constant columns are excluded.</li>
            <li>A seeded train/test split is made first (stratified for classification). Missing values that were already in the data are imputed with statistics fitted on the training part only.</li>
            <li>Corruption is applied to the training partition only. The test partition is never corrupted or remediated.</li>
            <li>Remediation is fitted on the corrupted training partition only.</li>
            <li>Scaling and one-hot encoding live inside a scikit-learn pipeline, so they are fitted on each condition's training data.</li>
            <li>The same model class, hyperparameters and random seed are used in all three conditions.</li>
          </ol>
          <p>With <i>repeats</i> &gt; 1 the whole procedure is run again with seeds <span className="font-mono">s, s+1, …</span>; each run re-draws the split, the corruption and the model seed, while the three conditions inside a run always share them. Headline numbers are means over runs.</p>
        </Section>

        <Section id="corruption" title="Controlled corruption">
          <p><b>Missing values</b> are injected completely at random (MCAR): either uniformly over the cells of the selected columns, or at the same rate in every selected column. Severity is the share of cells set to missing (low 5%, medium 10%, high 20%, or a custom rate).</p>
          <p><b>Class imbalance</b> is created by randomly undersampling one class (by default the smallest) in the training partition until the majority : minority ratio reaches the target (2:1, 5:1, 10:1 or custom). The test partition keeps its natural class balance.</p>
          <p><b>Outliers</b> are injected into a share of training rows of the selected numeric columns, either as extreme values (mean ± k·σ) or as IQR-based perturbations (Q3 + k·IQR or Q1 − k·IQR).</p>
          <p>Every report records the requested and achieved severity, the affected columns and rows, and the seed.</p>
        </Section>

        <Section id="remediation" title="Remediation techniques">
          {meta ? (
            <div className="grid gap-4 sm:grid-cols-3">
              {(["missing", "imbalance", "outliers"] as const).map((k) => (
                <div key={k} className="rounded-lg border border-line bg-surface p-4">
                  <div className="mb-2 text-[13px] font-semibold text-ink">{{ missing: "Missing values", imbalance: "Class imbalance", outliers: "Outliers" }[k]}</div>
                  <ul className="space-y-2 text-[13px]">{Object.entries(meta.remediation[k]).map(([m, r]) => <li key={m}><b className="text-ink">{r.label}.</b> {r.description}</li>)}</ul>
                </div>
              ))}
            </div>
          ) : <p>Loading…</p>}
          <p>Deletion methods are guarded: if a method would remove more than the allowed share of the training rows, or leave fewer than two classes, the experiment stops with an explanation instead of training on an unusable sample.</p>
        </Section>

        <Section id="models" title="Models and metrics">
          <p>Classification: Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbours and Support Vector Machine. Regression: Linear Regression, Decision Tree, Random Forest and K-Nearest Neighbours regressors (scikit-learn implementations). Distance- and gradient-based models get standardised numeric features.</p>
          <p>Classification metrics are accuracy, balanced accuracy, precision, recall, F1 and ROC-AUC (binary: for the chosen positive class; multi-class: macro averages and one-vs-rest AUC). Regression metrics are MAE, MSE, RMSE and R². All metrics are computed from the models' real predictions on the test partition.</p>
        </Section>

        <Section id="recovery" title="Recovery">
          <p>For a metric where higher is better:</p>
          <Formula>recovery % = (remediated − corrupted) ÷ (baseline − corrupted) × 100</Formula>
          <p>For an error metric where lower is better:</p>
          <Formula>recovery % = (corrupted − remediated) ÷ (corrupted − baseline) × 100</Formula>
          <p>Recovery is only reported when corruption actually hurt the metric by more than the smallest measurable change (one test row for accuracy-type metrics, 0.5% of the baseline error for MAE/MSE/RMSE, 0.005 for R²). Otherwise the result reads “corruption caused no loss” or “loss below measurable change” instead of a misleading percentage. Values above 100% are labelled “exceeded baseline”; negative values “remediation made it worse”.</p>
        </Section>

        <Section id="statistics" title="Statistical analysis">
          <p><b>McNemar's test</b> (classification) compares two models on the same test rows using only the discordant pairs — rows where exactly one model is right. With fewer than 25 discordant pairs the exact binomial version is used; otherwise the χ² version with continuity correction.</p>
          <p><b>Wilcoxon signed-rank test</b> compares paired absolute errors on the same test rows (regression) and the per-run metric values across repeated runs. With n non-zero differences the smallest possible two-sided p-value is 2 / 2ⁿ, so fewer than 6 runs can never reach p &lt; 0.05; the platform says so instead of reporting a meaningless test.</p>
          <p>The three comparisons (baseline–corrupted, corrupted–remediated, baseline–remediated) form one family; p-values are adjusted with the Holm–Bonferroni method at α = 0.05. A non-significant result means that no difference was detected, not that the conditions are equivalent.</p>
        </Section>

        <Section id="shap" title="SHAP explanations">
          <p>SHAP values are computed for a seeded random sample of test rows — the same rows for all three conditions — so that feature importance can be compared across conditions. The method follows the model family:</p>
          <ul className="list-disc space-y-1 pl-5">
            <li><b>Tree models</b>: exact path-dependent TreeSHAP, implemented in NumPy from the fitted scikit-learn trees.</li>
            <li><b>Linear models</b>: exact linear SHAP, φᵢ = wᵢ (xᵢ − E[xᵢ]), assuming independent features.</li>
            <li><b>KNN and SVM</b>: Kernel SHAP with a summarised background sample (an approximation; marked as such).</li>
          </ul>
          <p>One-hot encoded columns are summed back to their original feature. Every explanation reports its additivity error, the largest gap between the model output and base value + Σ SHAP. The implementation was checked against the reference <span className="font-mono">shap</span> package during development. SHAP values describe how a trained model uses the features; they are not causal effects.</p>
        </Section>

        <Section id="engines" title="Where the computation runs">
          <p>The same Python package (<span className="font-mono">backend/dq4ml</span>) runs in two places:</p>
          <ul className="list-disc space-y-1 pl-5">
            <li><b>FastAPI backend</b> for local or server use, with experiment history in SQLite via SQLAlchemy.</li>
            <li><b>In-browser engine</b> for the hosted static site: CPython compiled to WebAssembly (Pyodide) runs NumPy, pandas, SciPy, scikit-learn and imbalanced-learn inside a web worker. Datasets and the SQLite history are stored in the browser's IndexedDB, so nothing leaves the visitor's device and pages survive a refresh.</li>
          </ul>
          <p>A cross-engine check runs the same configuration in both engines; the metrics are identical. {status.kind === "browser" ? "You are using the in-browser engine." : "You are using the FastAPI backend."}</p>
        </Section>

        <Section id="limitations" title="Limitations">
          <ul className="list-disc space-y-1 pl-5">
            <li>Only MCAR missingness is simulated; MAR and MNAR mechanisms are not.</li>
            <li>Imbalance is created by undersampling, so the corrupted condition also has fewer training rows; part of the effect is sample size.</li>
            <li>Conclusions hold for the dataset, split protocol, severity and model that were tested. They do not show that a remediation technique is best in general.</li>
            <li>The in-browser engine has smaller limits (upload size, rows, SHAP rows) and is slower than the server; very large forests are explained on fewer rows to stay within a compute budget, which is stated on the result.</li>
            <li>Browser history belongs to one browser profile; clearing site data deletes it. Only one tab can use the local database at a time.</li>
            <li>Kernel SHAP for KNN and SVM is approximate.</li>
          </ul>
        </Section>

        <Section id="references" title="References">
          <ol className="list-decimal space-y-1.5 pl-5 text-[13.5px]">
            <li>L. Budach, M. Feuerpfeil, N. Ihde, A. Nathansen, N. Noack, H. Patzlaff, F. Naumann, H. Harmouch. The Effects of Data Quality on Machine Learning Performance. arXiv:2207.14529, 2022. Code: github.com/HPI-Information-Systems/DQ4AI (used as a conceptual reference only).</li>
            <li>S. M. Lundberg, S.-I. Lee. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.</li>
            <li>S. M. Lundberg et al. From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence 2, 56–67, 2020.</li>
            <li>N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer. SMOTE: Synthetic Minority Over-sampling Technique. JAIR 16, 321–357, 2002.</li>
            <li>Q. McNemar. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12, 153–157, 1947.</li>
            <li>F. Wilcoxon. Individual Comparisons by Ranking Methods. Biometrics Bulletin 1(6), 80–83, 1945.</li>
            <li>S. Holm. A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6(2), 65–70, 1979.</li>
            <li>F. Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830, 2011.</li>
            <li>G. Lemaître, F. Nogueira, C. K. Aridas. Imbalanced-learn: A Python Toolbox to Tackle the Curse of Imbalanced Datasets in Machine Learning. JMLR 18(17), 1–5, 2017.</li>
            <li>Pyodide: Python with the scientific stack, compiled to WebAssembly. pyodide.org.</li>
          </ol>
        </Section>
      </article>
    </div>
  );
}
