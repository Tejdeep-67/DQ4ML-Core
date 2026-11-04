import { useLocation, Link, useNavigate, useSearchParams } from 'react-router-dom';
import { CheckCircle2, AlertCircle, Database, ArrowRight, Loader2 } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import type { ResearchRunResult, ExperimentResult } from '../types';
import { useState, useEffect } from 'react';
import { apiClient } from '../api/client';

export default function ResultsPage() {
  const location = useLocation();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const runId = searchParams.get('run_id');
  
  const [result, setResult] = useState<ResearchRunResult | undefined>(location.state?.result as ResearchRunResult | undefined);
  const [isLoading, setIsLoading] = useState(!result && !!runId);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!result && runId) {
      const fetchRun = async () => {
        setIsLoading(true);
        try {
          const response = await apiClient.get(`/experiments/${runId}`);
          const data = response.data;
          
          const adaptExperiment = (exp: any): ExperimentResult | null => {
            if (!exp) return null;
            if (exp.ml_evaluation) return exp;
            return {
              experiment_id: exp.experiment_id || exp.id,
              timestamp: exp.timestamp,
              dataset_info: {
                name: exp.dataset_name,
                original_shape: exp.dataset_shape || [0, 0]
              },
              target_column: exp.target_column,
              corruption_type: exp.corruption_type,
              corruption_severity: exp.corruption_severity,
              remediation_strategy: exp.remediation_strategy,
              model_name: exp.model_name,
              random_seed: exp.random_seed,
              corruption_metadata: exp.corruption_parameters || {},
              remediation_metadata: exp.remediation_parameters || {},
              ml_evaluation: {
                metrics: exp.evaluation_metrics || {}
              },
              experiment_status: exp.experiment_status || exp.status,
              error_message: exp.error_message
            } as ExperimentResult;
          };

          const normalizedResult: ResearchRunResult = {
            ...data,
            experiment_status: data.status || data.experiment_status,
            baseline: adaptExperiment(data.baseline),
            corrupted: adaptExperiment(data.corrupted),
            remediated: adaptExperiment(data.remediated),
          };
          setResult(normalizedResult);
        } catch (err: any) {
          setError(err.response?.data?.detail || err.message || 'Failed to fetch experiment.');
        } finally {
          setIsLoading(false);
        }
      };
      fetchRun();
    }
  }, [result, runId]);

  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-gray-200 shadow-sm">
        <Loader2 size={32} className="text-blue-600 animate-spin mb-4" />
        <p className="text-sm text-gray-500">Loading result data...</p>
      </div>
    );
  }

  if (error || !result || result.experiment_status === 'FAILED') {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-dashed border-gray-300 shadow-sm">
        <div className="w-12 h-12 bg-red-50 rounded-full flex items-center justify-center mb-4 border border-red-100">
          <AlertCircle className="text-red-500" size={24} />
        </div>
        <h3 className="text-lg font-medium text-gray-900 mb-2">Result Unavailable</h3>
        <p className="text-sm text-gray-500 mb-6 text-center max-w-sm">
          {error || 'There is no valid experiment payload in the current state.'}
        </p>
        <div className="flex gap-3">
          <button 
            onClick={() => navigate('/history')}
            className="bg-white border border-gray-300 text-gray-700 px-5 py-2.5 rounded-lg font-medium text-sm hover:bg-gray-50 transition-colors shadow-sm"
          >
            Go to History
          </button>
          <button 
            onClick={() => navigate('/experiment')}
            className="bg-blue-600 text-white px-5 py-2.5 rounded-lg font-medium text-sm hover:bg-blue-700 transition-colors shadow-sm"
          >
            Run an Experiment
          </button>
        </div>
      </div>
    );
  }

  // Helper to safely format numbers
  const formatMetric = (val: number | null | undefined) => {
    if (val === null || val === undefined) return 'N/A';
    return (val * 100).toFixed(2) + '%';
  };

  const baselineMetrics = result.baseline?.ml_evaluation?.metrics;
  const corruptedMetrics = result.corrupted?.ml_evaluation?.metrics;
  const remediatedMetrics = result.remediated?.ml_evaluation?.metrics;

  const chartData = [
    {
      name: 'Accuracy',
      Baseline: baselineMetrics?.accuracy || 0,
      Corrupted: corruptedMetrics?.accuracy || 0,
      Remediated: remediatedMetrics?.accuracy || 0,
    },
    {
      name: 'F1 Score',
      Baseline: baselineMetrics?.f1_score || 0,
      Corrupted: corruptedMetrics?.f1_score || 0,
      Remediated: remediatedMetrics?.f1_score || 0,
    },
    {
      name: 'Precision',
      Baseline: baselineMetrics?.precision || 0,
      Corrupted: corruptedMetrics?.precision || 0,
      Remediated: remediatedMetrics?.precision || 0,
    },
    {
      name: 'Recall',
      Baseline: baselineMetrics?.recall || 0,
      Corrupted: corruptedMetrics?.recall || 0,
      Remediated: remediatedMetrics?.recall || 0,
    }
  ];

  // Optional ROC AUC if valid
  if (baselineMetrics?.roc_auc != null) {
    chartData.push({
      name: 'ROC AUC',
      Baseline: baselineMetrics.roc_auc || 0,
      Corrupted: corruptedMetrics?.roc_auc || 0,
      Remediated: remediatedMetrics?.roc_auc || 0,
    });
  }

  // Calculate simple differences for remediation effect (F1 Score)
  const getF1Diff = () => {
    const b = baselineMetrics?.f1_score;
    const c = corruptedMetrics?.f1_score;
    const r = remediatedMetrics?.f1_score;
    if (b == null || c == null || r == null) return null;
    
    return {
      drop: (b - c).toFixed(4),
      recovery: (r - c).toFixed(4),
      gap: (b - r).toFixed(4)
    };
  };

  const f1Diff = getF1Diff();

  return (
    <div className="space-y-6 animate-in fade-in duration-500 pb-12">
      {/* Header */}
      <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm flex flex-col md:flex-row md:items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="bg-green-100 text-green-700 px-2 py-0.5 rounded text-xs font-semibold uppercase tracking-wider flex items-center gap-1">
              <CheckCircle2 size={12} /> Success
            </span>
            <span className="text-xs text-gray-400 font-mono">{result.research_run_id}</span>
          </div>
          <h2 className="text-2xl font-bold text-gray-900 mt-2">Research Run Results</h2>
          <p className="text-sm text-gray-500 mt-1 flex items-center gap-2">
            <Database size={14} /> {result.dataset_name} | Target: {result.target_column}
          </p>
        </div>
        <div className="flex gap-3">
          <Link to="/experiment" className="px-4 py-2 bg-gray-50 border border-gray-200 text-gray-700 rounded-lg text-sm font-medium hover:bg-gray-100 transition-colors">
            Run Another
          </Link>
          <Link to={`/analysis?run_id=${result.research_run_id}`} state={{ result }} className="px-4 py-2 bg-blue-50 border border-blue-200 text-blue-700 rounded-lg text-sm font-medium hover:bg-blue-100 transition-colors">
            View Analysis
          </Link>
        </div>
      </div>

      {/* Configuration Summary */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-white p-4 rounded-lg border border-gray-200 shadow-sm">
          <span className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">DQ Problem</span>
          <span className="text-sm font-medium text-gray-900">{result.corruption_type}</span>
        </div>
        <div className="bg-white p-4 rounded-lg border border-gray-200 shadow-sm">
          <span className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Severity</span>
          <span className="text-sm font-medium text-gray-900">{(result.corruption_severity * 100).toFixed(0)}%</span>
        </div>
        <div className="bg-white p-4 rounded-lg border border-gray-200 shadow-sm">
          <span className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Remediation</span>
          <span className="text-sm font-medium text-gray-900">{result.remediation_strategy}</span>
        </div>
        <div className="bg-white p-4 rounded-lg border border-gray-200 shadow-sm">
          <span className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">ML Model</span>
          <span className="text-sm font-medium text-gray-900">{result.model_name.replace('_', ' ').toUpperCase()}</span>
        </div>
      </div>

      {/* Progression */}
      <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
        <h3 className="text-sm font-semibold text-gray-900 mb-6 uppercase tracking-wider">Experiment Progression</h3>
        <div className="flex flex-col md:flex-row items-center justify-between gap-4">
          {/* Baseline */}
          <div className="flex-1 w-full bg-gray-50 p-5 rounded-lg border border-gray-200 text-center relative">
            <h4 className="font-semibold text-gray-900 mb-1">Baseline</h4>
            <p className="text-xs text-gray-500 mb-3">Clean Data</p>
            <div className="inline-block bg-white px-3 py-1 rounded border border-gray-200 shadow-sm text-sm font-bold text-blue-600">
              Acc: {formatMetric(baselineMetrics?.accuracy)}
            </div>
          </div>
          
          <div className="text-gray-300 hidden md:block"><ArrowRight size={24} /></div>
          <div className="text-gray-300 md:hidden"><ArrowRight size={24} className="rotate-90" /></div>

          {/* Corrupted */}
          <div className="flex-1 w-full bg-red-50/50 p-5 rounded-lg border border-red-100 text-center relative">
            <h4 className="font-semibold text-red-900 mb-1">Corrupted</h4>
            <p className="text-xs text-red-500 mb-3">{result.corruption_type}</p>
            <div className="inline-block bg-white px-3 py-1 rounded border border-red-200 shadow-sm text-sm font-bold text-red-600">
              Acc: {formatMetric(corruptedMetrics?.accuracy)}
            </div>
          </div>

          <div className="text-gray-300 hidden md:block"><ArrowRight size={24} /></div>
          <div className="text-gray-300 md:hidden"><ArrowRight size={24} className="rotate-90" /></div>

          {/* Remediated */}
          <div className="flex-1 w-full bg-green-50/50 p-5 rounded-lg border border-green-100 text-center relative">
            <h4 className="font-semibold text-green-900 mb-1">Remediated</h4>
            <p className="text-xs text-green-600 mb-3">{result.remediation_strategy}</p>
            <div className="inline-block bg-white px-3 py-1 rounded border border-green-200 shadow-sm text-sm font-bold text-green-600">
              Acc: {formatMetric(remediatedMetrics?.accuracy)}
            </div>
          </div>
        </div>
      </div>

      {/* Metrics Comparison & Chart */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Table */}
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden flex flex-col">
          <div className="px-6 py-4 border-b border-gray-100 bg-gray-50/50">
            <h3 className="font-semibold text-gray-800 text-sm">Metrics Comparison</h3>
          </div>
          <div className="p-0 overflow-x-auto">
            <table className="w-full text-sm text-left whitespace-nowrap">
              <thead className="text-xs text-gray-500 bg-gray-50 uppercase">
                <tr>
                  <th className="px-6 py-4 font-medium">Metric</th>
                  <th className="px-6 py-4 font-medium text-blue-700">Baseline</th>
                  <th className="px-6 py-4 font-medium text-red-700">Corrupted</th>
                  <th className="px-6 py-4 font-medium text-green-700">Remediated</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100">
                <tr className="hover:bg-gray-50">
                  <td className="px-6 py-4 font-medium text-gray-900">Accuracy</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(baselineMetrics?.accuracy)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(corruptedMetrics?.accuracy)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(remediatedMetrics?.accuracy)}</td>
                </tr>
                <tr className="hover:bg-gray-50">
                  <td className="px-6 py-4 font-medium text-gray-900">F1 Score</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(baselineMetrics?.f1_score)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(corruptedMetrics?.f1_score)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(remediatedMetrics?.f1_score)}</td>
                </tr>
                <tr className="hover:bg-gray-50">
                  <td className="px-6 py-4 font-medium text-gray-900">Precision</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(baselineMetrics?.precision)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(corruptedMetrics?.precision)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(remediatedMetrics?.precision)}</td>
                </tr>
                <tr className="hover:bg-gray-50">
                  <td className="px-6 py-4 font-medium text-gray-900">Recall</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(baselineMetrics?.recall)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(corruptedMetrics?.recall)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(remediatedMetrics?.recall)}</td>
                </tr>
                <tr className="hover:bg-gray-50">
                  <td className="px-6 py-4 font-medium text-gray-900">ROC AUC</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(baselineMetrics?.roc_auc)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(corruptedMetrics?.roc_auc)}</td>
                  <td className="px-6 py-4 text-gray-700 font-mono">{formatMetric(remediatedMetrics?.roc_auc)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Chart */}
        <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm flex flex-col">
          <h3 className="font-semibold text-gray-800 text-sm mb-6">Performance Visualization</h3>
          <div className="flex-1 w-full h-64 min-h-[250px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                margin={{ top: 5, right: 10, left: -20, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E7EB" />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} domain={[0, 1]} />
                <Tooltip 
                  cursor={{ fill: '#F3F4F6' }}
                  contentStyle={{ borderRadius: '8px', border: '1px solid #E5E7EB', boxShadow: '0 4px 6px -1px rgba(0, 0, 0, 0.1)' }}
                />
                <Legend iconType="circle" wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="Baseline" fill="#3B82F6" radius={[2, 2, 0, 0]} />
                <Bar dataKey="Corrupted" fill="#EF4444" radius={[2, 2, 0, 0]} />
                <Bar dataKey="Remediated" fill="#10B981" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Remediation Effect & Data Quality Impact */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
          <h3 className="font-semibold text-gray-800 text-sm mb-4">Remediation Effect (F1 Score)</h3>
          {f1Diff ? (
            <div className="space-y-4">
              <div className="flex justify-between items-center pb-3 border-b border-gray-100">
                <span className="text-sm text-gray-600">Degradation (Baseline → Corrupted)</span>
                <span className="font-mono text-sm text-red-600 font-medium">-{f1Diff.drop}</span>
              </div>
              <div className="flex justify-between items-center pb-3 border-b border-gray-100">
                <span className="text-sm text-gray-600">Recovery (Corrupted → Remediated)</span>
                <span className="font-mono text-sm text-green-600 font-medium">+{f1Diff.recovery}</span>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-sm text-gray-600">Final Gap (Baseline vs Remediated)</span>
                <span className="font-mono text-sm text-gray-900 font-medium">{f1Diff.gap}</span>
              </div>
            </div>
          ) : (
            <p className="text-sm text-gray-500">Metrics unavailable for calculation.</p>
          )}
        </div>

        <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
          <h3 className="font-semibold text-gray-800 text-sm mb-4">Data Quality Impact</h3>
          {result.corrupted?.corruption_metadata ? (
            <div className="space-y-3">
              {Object.entries(result.corrupted.corruption_metadata).map(([key, value]) => {
                // Ignore simple keys
                if (key === 'strategy' || key === 'severity' || key === 'target_column' || key === 'corruption_type') return null;
                
                return (
                  <div key={key} className="bg-gray-50 px-4 py-2.5 rounded border border-gray-100 flex justify-between items-center">
                    <span className="text-sm text-gray-600 capitalize">{key.replace(/_/g, ' ')}</span>
                    <span className="font-mono text-sm font-medium text-gray-900">
                      {typeof value === 'object' ? JSON.stringify(value) : String(value)}
                    </span>
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="text-sm text-gray-500">No corruption metadata available.</p>
          )}
        </div>
      </div>
    </div>
  );
}
