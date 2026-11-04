import { Fragment } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, Database, AlertCircle, Wand2, BarChart3, Binary } from 'lucide-react';

export default function OverviewPage() {
  const workflowSteps = [
    { icon: Database, label: 'Dataset', desc: 'Upload CSV & Profile' },
    { icon: AlertCircle, label: 'Quality Issue', desc: 'Inject missing/outliers' },
    { icon: Wand2, label: 'Remediation', desc: 'Apply fixes' },
    { icon: Binary, label: 'ML Eval', desc: 'Train & test model' },
    { icon: BarChart3, label: 'Analysis', desc: 'Compare & explain' }
  ];

  return (
    <div className="space-y-8 animate-in fade-in duration-500">
      <div className="bg-white p-8 rounded-xl border border-gray-200 shadow-sm">
        <h1 className="text-2xl font-bold text-gray-900 mb-3">Data Quality Remediation in Tabular Machine Learning</h1>
        <p className="text-gray-600 max-w-3xl leading-relaxed">
          A systematic experimental platform designed to study how data quality problems (like missing values, outliers, and class imbalance) degrade machine learning performance, and how different remediation strategies recover that performance.
        </p>
        <div className="mt-6">
          <Link 
            to="/dataset" 
            className="inline-flex items-center gap-2 bg-blue-600 text-white px-5 py-2.5 rounded-lg font-medium hover:bg-blue-700 transition-colors"
          >
            Start Experiment <ArrowRight size={18} />
          </Link>
        </div>
      </div>

      <div>
        <h2 className="text-lg font-semibold text-gray-800 mb-4">Research Workflow</h2>
        <div className="flex flex-col md:flex-row items-center justify-between gap-4">
          {workflowSteps.map((step, idx) => {
            const Icon = step.icon;
            return (
              <Fragment key={idx}>
                <div className="flex-1 bg-white p-5 rounded-lg border border-gray-200 shadow-sm flex flex-col items-center text-center hover:border-blue-300 hover:shadow-md transition-all">
                  <div className="w-12 h-12 bg-blue-50 text-blue-600 rounded-full flex items-center justify-center mb-3">
                    <Icon size={24} />
                  </div>
                  <h3 className="font-semibold text-gray-900 text-sm mb-1">{step.label}</h3>
                  <p className="text-xs text-gray-500">{step.desc}</p>
                </div>
                {idx < workflowSteps.length - 1 && (
                  <div className="hidden md:block text-gray-300">
                    <ArrowRight size={20} />
                  </div>
                )}
              </Fragment>
            );
          })}
        </div>
      </div>
      
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white p-6 rounded-lg border border-gray-200 shadow-sm">
          <h3 className="font-semibold text-gray-900 mb-2">Controlled Corruption</h3>
          <p className="text-sm text-gray-600 leading-relaxed">
            The platform introduces systematic, reproducible data quality issues into a clean dataset. By holding the random seed and ML model constant, we can perfectly isolate the impact of the data quality degradation.
          </p>
        </div>
        <div className="bg-white p-6 rounded-lg border border-gray-200 shadow-sm">
          <h3 className="font-semibold text-gray-900 mb-2">Algorithmic Remediation</h3>
          <p className="text-sm text-gray-600 leading-relaxed">
            Apply statistical and machine learning techniques (like KNN Imputation, Isolation Forests, or SMOTE) to attempt to recover the original signal. The platform tracks baseline, corrupted, and remediated states side-by-side.
          </p>
        </div>
      </div>
    </div>
  );
}
