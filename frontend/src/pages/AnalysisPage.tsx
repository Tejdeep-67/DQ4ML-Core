import { useLocation, Link, useNavigate, useSearchParams } from 'react-router-dom';
import { AlertCircle, Database, BarChart2, Activity, ArrowLeft, Loader2 } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import type { ResearchRunResult, ExperimentResult } from '../types';
import { useState, useEffect } from 'react';
import { apiClient } from '../api/client';

export default function AnalysisPage() {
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
        <p className="text-sm text-gray-500">Loading analysis data...</p>
      </div>
    );
  }

  if (error || !result || result.experiment_status === 'FAILED') {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-dashed border-gray-300 shadow-sm">
        <div className="w-12 h-12 bg-red-50 rounded-full flex items-center justify-center mb-4 border border-red-100">
          <AlertCircle className="text-red-500" size={24} />
        </div>
        <h3 className="text-lg font-medium text-gray-900 mb-2">Analysis Unavailable</h3>
        <p className="text-sm text-gray-500 mb-6 text-center max-w-sm">
          {error || 'There is no valid experiment payload available for analysis.'}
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

  const { statistical_analysis_results, shap_results } = result;

  // Helper to safely format p-values
  const formatPValue = (p: number | undefined) => {
    if (p === undefined) return 'N/A';
    if (p < 0.001) return '< 0.001';
    return p.toFixed(4);
  };

  // Prepare SHAP chart data for top 10 features
  const prepareShapData = (shapDict: Record<string, any> | undefined) => {
    if (!shapDict || shapDict.status !== 'SUCCESS' || !shapDict.feature_importance) return [];
    
    return Object.entries(shapDict.feature_importance)
      .slice(0, 10)
      .map(([name, value]) => ({
        name: name.length > 15 ? name.substring(0, 12) + '...' : name,
        fullName: name,
        value: Number(value)
      }));
  };

  const baselineShap = prepareShapData(shap_results?.baseline);
  const remediatedShap = prepareShapData(shap_results?.remediated);

  return (
    <div className="space-y-6 animate-in fade-in duration-500 pb-12">
      {/* Header */}
      <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm flex flex-col md:flex-row md:items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="text-xs text-gray-400 font-mono">Run ID: {result.research_run_id}</span>
          </div>
          <h2 className="text-2xl font-bold text-gray-900 mt-2">Research Analysis</h2>
          <p className="text-sm text-gray-500 mt-1 flex items-center gap-2">
            <Database size={14} /> {result.dataset_name} | Target: {result.target_column}
          </p>
        </div>
        <div className="flex gap-3">
          <Link to={`/results?run_id=${result.research_run_id}`} state={{ result }} className="flex items-center gap-2 px-4 py-2 bg-gray-50 border border-gray-200 text-gray-700 rounded-lg text-sm font-medium hover:bg-gray-100 transition-colors">
            <ArrowLeft size={16} /> Back to Results
          </Link>
        </div>
      </div>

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

      {/* Statistical Analysis Section */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
        <div className="px-6 py-5 border-b border-gray-100 flex items-center gap-3">
          <Activity className="text-blue-600" size={20} />
          <h3 className="font-semibold text-gray-900 text-lg">Statistical Analysis</h3>
        </div>
        
        <div className="p-6">
          <p className="text-sm text-gray-600 mb-6 max-w-4xl leading-relaxed">
            McNemar's test compares paired classification predictions between two conditions evaluated on the same test observations. 
            It determines if the proportion of errors differs significantly between the two conditions.
          </p>

          {!statistical_analysis_results || Object.keys(statistical_analysis_results).length === 0 ? (
            <div className="p-4 bg-gray-50 border border-gray-200 rounded-md text-sm text-gray-500">
              Statistical analysis is unavailable for this experiment configuration.
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {['baseline_vs_corrupted', 'corrupted_vs_remediated', 'baseline_vs_remediated'].map((comparisonKey) => {
                const statRes = statistical_analysis_results[comparisonKey];
                if (!statRes || statRes.status !== 'SUCCESS') return null;
                
                return (
                  <div key={comparisonKey} className="border border-gray-200 rounded-lg p-5 bg-gray-50/50">
                    <h4 className="font-semibold text-gray-800 text-sm mb-4 border-b border-gray-200 pb-2">
                      {statRes.conditions_compared}
                    </h4>
                    
                    <div className="space-y-3 mb-4">
                      <div className="flex justify-between">
                        <span className="text-sm text-gray-500">Test Statistic (Chi²)</span>
                        <span className="text-sm font-mono text-gray-900">{statRes.test_statistic?.toFixed(4)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-sm text-gray-500">p-value</span>
                        <span className="text-sm font-mono text-gray-900">{formatPValue(statRes.p_value)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-sm text-gray-500">Significance (α=0.05)</span>
                        <span className={`text-sm font-medium ${statRes.significant ? 'text-blue-700' : 'text-gray-600'}`}>
                          {statRes.significant ? 'Statistically significant' : 'Not significant'}
                        </span>
                      </div>
                    </div>
                    
                    {statRes.effect_size && (
                      <div className="bg-white p-3 rounded border border-gray-200">
                        <span className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Effect Size Discrepancy</span>
                        <p className="text-xs text-gray-600 leading-relaxed">{statRes.effect_size_info}</p>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* SHAP Explainability Section */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
        <div className="px-6 py-5 border-b border-gray-100 flex items-center gap-3">
          <BarChart2 className="text-blue-600" size={20} />
          <h3 className="font-semibold text-gray-900 text-lg">SHAP Explainability (Feature Importance)</h3>
        </div>
        
        <div className="p-6">
          <p className="text-sm text-gray-600 mb-6 max-w-4xl leading-relaxed">
            Higher mean absolute SHAP values indicate that a feature had a larger average contribution to the model's predictions in the evaluated sample. 
            This does not necessarily imply causality.
          </p>

          {!shap_results || Object.keys(shap_results).length === 0 ? (
            <div className="p-4 bg-gray-50 border border-gray-200 rounded-md text-sm text-gray-500">
              SHAP analysis is unavailable for this experiment configuration.
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              
              {/* Baseline SHAP */}
              {shap_results.baseline?.status === 'SUCCESS' ? (
                <div className="border border-gray-200 rounded-lg p-5">
                  <h4 className="font-semibold text-gray-800 text-sm mb-4 text-center">Baseline Model (Top 10)</h4>
                  <div className="w-full h-80">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={baselineShap}
                        layout="vertical"
                        margin={{ top: 5, right: 30, left: 40, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} stroke="#E5E7EB" />
                        <XAxis type="number" tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} />
                        <YAxis dataKey="name" type="category" tick={{ fontSize: 12, fill: '#4B5563' }} axisLine={false} tickLine={false} />
                        <Tooltip 
                          cursor={{ fill: '#F3F4F6' }}
                          contentStyle={{ borderRadius: '8px', border: '1px solid #E5E7EB', fontSize: '12px' }}
                          formatter={(value: any, _name: any, props: any) => [Number(value).toFixed(4), props.payload.fullName]}
                        />
                        <Bar dataKey="value" fill="#3B82F6" radius={[0, 4, 4, 0]} barSize={20} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ) : (
                <div className="border border-gray-200 rounded-lg p-5 flex items-center justify-center text-sm text-gray-500 bg-gray-50">
                  {shap_results.baseline?.error_message || 'Baseline SHAP unavailable.'}
                </div>
              )}

              {/* Remediated SHAP */}
              {shap_results.remediated?.status === 'SUCCESS' ? (
                <div className="border border-gray-200 rounded-lg p-5">
                  <h4 className="font-semibold text-gray-800 text-sm mb-4 text-center">Remediated Model (Top 10)</h4>
                  <div className="w-full h-80">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={remediatedShap}
                        layout="vertical"
                        margin={{ top: 5, right: 30, left: 40, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} stroke="#E5E7EB" />
                        <XAxis type="number" tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} />
                        <YAxis dataKey="name" type="category" tick={{ fontSize: 12, fill: '#4B5563' }} axisLine={false} tickLine={false} />
                        <Tooltip 
                          cursor={{ fill: '#F3F4F6' }}
                          contentStyle={{ borderRadius: '8px', border: '1px solid #E5E7EB', fontSize: '12px' }}
                          formatter={(value: any, _name: any, props: any) => [Number(value).toFixed(4), props.payload.fullName]}
                        />
                        <Bar dataKey="value" fill="#10B981" radius={[0, 4, 4, 0]} barSize={20} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ) : (
                <div className="border border-gray-200 rounded-lg p-5 flex items-center justify-center text-sm text-gray-500 bg-gray-50">
                  {shap_results.remediated?.error_message || 'Remediated SHAP unavailable.'}
                </div>
              )}
              
            </div>
          )}
        </div>
      </div>

      {/* Descriptive Interpretation */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <h3 className="font-semibold text-gray-900 text-sm mb-3 uppercase tracking-wider">Research Notes</h3>
        <ul className="list-disc pl-5 space-y-2 text-sm text-gray-600">
          {result.corrupted?.ml_evaluation?.metrics && result.baseline?.ml_evaluation?.metrics && (
             <li>
               The corrupted condition produced an F1-score of {(result.corrupted.ml_evaluation.metrics.f1_score * 100).toFixed(2)}%, 
               compared to the baseline F1-score of {(result.baseline.ml_evaluation.metrics.f1_score * 100).toFixed(2)}%.
             </li>
          )}
          {statistical_analysis_results?.baseline_vs_remediated?.status === 'SUCCESS' && (
             <li>
               The p-value comparing the baseline model to the remediated model is {formatPValue(statistical_analysis_results.baseline_vs_remediated.p_value)}, 
               which is {statistical_analysis_results.baseline_vs_remediated.significant ? 'statistically significant' : 'not statistically significant'} according to the configured threshold (α=0.05).
             </li>
          )}
          {shap_results?.baseline?.status === 'SUCCESS' && baselineShap.length > 0 && (
             <li>
               In the baseline model, <strong>{baselineShap[0].fullName}</strong> has the highest mean absolute SHAP importance.
             </li>
          )}
          {shap_results?.remediated?.status === 'SUCCESS' && remediatedShap.length > 0 && (
             <li>
               In the remediated model, <strong>{remediatedShap[0].fullName}</strong> has the highest mean absolute SHAP importance.
             </li>
          )}
        </ul>
      </div>

    </div>
  );
}
