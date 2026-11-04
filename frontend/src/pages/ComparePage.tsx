import { useState, useEffect, useMemo } from 'react';
import { LineChart as LineChartIcon, AlertCircle, Loader2, Info } from 'lucide-react';
import { apiClient } from '../api/client';
import type { ResearchRunResult, ExperimentResult } from '../types';
import { 
  BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer 
} from 'recharts';

export default function ComparePage() {
  const [runs, setRuns] = useState<ResearchRunResult[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Compare mode: 'severity' | 'model' | 'remediation'
  const [compareMode, setCompareMode] = useState<'severity' | 'model' | 'remediation'>('severity');
  
  // Selected metric
  const [metric, setMetric] = useState<string>('f1_score');

  // Filters
  const [selectedDataset, setSelectedDataset] = useState<string>('');
  const [selectedProblem, setSelectedProblem] = useState<string>('');
  const [selectedSeverity, setSelectedSeverity] = useState<string>(''); // as string for dropdown
  const [selectedRemediation, setSelectedRemediation] = useState<string>('');
  const [selectedModel, setSelectedModel] = useState<string>('');

  useEffect(() => {
    const fetchAllData = async () => {
      setIsLoading(true);
      setError(null);
      try {
        // Fetch list
        const listRes = await apiClient.get('/experiments');
        const ids = listRes.data.map((r: any) => r.research_run_id);
        
        // Fetch details
        const detailsPromises = ids.map((id: string) => apiClient.get(`/experiments/${id}`));
        const detailsResponses = await Promise.all(detailsPromises);
        
        const adaptExperiment = (exp: any): ExperimentResult | null => {
          if (!exp) return null;
          if (exp.ml_evaluation) return exp;
          return {
            ...exp,
            ml_evaluation: { metrics: exp.evaluation_metrics || {} },
            corruption_metadata: exp.corruption_parameters || {},
            remediation_metadata: exp.remediation_parameters || {}
          } as ExperimentResult;
        };

        const detailedRuns = detailsResponses.map(res => {
          const r = res.data;
          return {
            ...r,
            baseline: adaptExperiment(r.baseline),
            corrupted: adaptExperiment(r.corrupted),
            remediated: adaptExperiment(r.remediated),
          } as ResearchRunResult;
        });

        const successRuns = detailedRuns.filter(r => r.experiment_status === 'SUCCESS' || (r as any).status === 'SUCCESS');
        setRuns(successRuns);

        // Set defaults
        if (successRuns.length > 0) {
          setSelectedDataset(successRuns[0].dataset_name);
          setSelectedProblem(successRuns[0].corruption_type);
          setSelectedSeverity(successRuns[0].corruption_severity.toString());
          setSelectedRemediation(successRuns[0].remediation_strategy);
          setSelectedModel(successRuns[0].model_name);
        }
      } catch (err: any) {
        console.error(err);
        setError(err.message || 'Failed to load comparison data.');
      } finally {
        setIsLoading(false);
      }
    };
    fetchAllData();
  }, []);

  // Options for dropdowns based on available data
  const datasets = useMemo(() => Array.from(new Set(runs.map(r => r.dataset_name))), [runs]);
  
  // Filter runs down to the selected dataset to determine available options for that dataset
  const datasetRuns = useMemo(() => runs.filter(r => r.dataset_name === selectedDataset), [runs, selectedDataset]);
  
  const problems = useMemo(() => Array.from(new Set(datasetRuns.map(r => r.corruption_type))), [datasetRuns]);
  
  // For severity, model, remediation, we depend on the compareMode to NOT filter by that dimension
  const getAvailableOptions = (dimension: 'severity' | 'model' | 'remediation') => {
    let filtered = datasetRuns;
    if (selectedProblem) filtered = filtered.filter(r => r.corruption_type === selectedProblem);
    
    if (dimension !== 'severity' && selectedSeverity) filtered = filtered.filter(r => r.corruption_severity.toString() === selectedSeverity);
    if (dimension !== 'remediation' && selectedRemediation) filtered = filtered.filter(r => r.remediation_strategy === selectedRemediation);
    if (dimension !== 'model' && selectedModel) filtered = filtered.filter(r => r.model_name === selectedModel);
    
    if (dimension === 'severity') return Array.from(new Set(filtered.map(r => r.corruption_severity.toString()))).sort((a,b) => parseFloat(a)-parseFloat(b));
    if (dimension === 'remediation') return Array.from(new Set(filtered.map(r => r.remediation_strategy)));
    if (dimension === 'model') return Array.from(new Set(filtered.map(r => r.model_name)));
    return [];
  };

  const severities = getAvailableOptions('severity');
  const remediations = getAvailableOptions('remediation');
  const models = getAvailableOptions('model');

  // Chart Data Generation
  const chartData = useMemo(() => {
    let filtered = datasetRuns.filter(r => r.corruption_type === selectedProblem);
    
    if (compareMode === 'severity') {
      filtered = filtered.filter(r => r.remediation_strategy === selectedRemediation && r.model_name === selectedModel);
      // Sort by severity
      filtered.sort((a, b) => a.corruption_severity - b.corruption_severity);
      
      return filtered.map(r => ({
        name: `${(r.corruption_severity * 100).toFixed(0)}%`,
        Baseline: (r.baseline?.ml_evaluation?.metrics as any)?.[metric] || 0,
        Corrupted: (r.corrupted?.ml_evaluation?.metrics as any)?.[metric] || 0,
        Remediated: (r.remediated?.ml_evaluation?.metrics as any)?.[metric] || 0,
      }));
    } 
    else if (compareMode === 'model') {
      filtered = filtered.filter(r => r.remediation_strategy === selectedRemediation && r.corruption_severity.toString() === selectedSeverity);
      
      return filtered.map(r => ({
        name: r.model_name.replace('_', ' ').toUpperCase(),
        Baseline: (r.baseline?.ml_evaluation?.metrics as any)?.[metric] || 0,
        Corrupted: (r.corrupted?.ml_evaluation?.metrics as any)?.[metric] || 0,
        Remediated: (r.remediated?.ml_evaluation?.metrics as any)?.[metric] || 0,
      }));
    }
    else if (compareMode === 'remediation') {
      filtered = filtered.filter(r => r.model_name === selectedModel && r.corruption_severity.toString() === selectedSeverity);
      
      return filtered.map(r => ({
        name: r.remediation_strategy,
        Baseline: (r.baseline?.ml_evaluation?.metrics as any)?.[metric] || 0,
        Corrupted: (r.corrupted?.ml_evaluation?.metrics as any)?.[metric] || 0,
        Remediated: (r.remediated?.ml_evaluation?.metrics as any)?.[metric] || 0,
      }));
    }
    return [];
  }, [datasetRuns, compareMode, selectedProblem, selectedSeverity, selectedRemediation, selectedModel, metric]);

  // Effectiveness / Recovery Table Calculation
  const recoveryData = useMemo(() => {
    let filtered = datasetRuns.filter(r => r.corruption_type === selectedProblem);
    if (compareMode === 'severity') {
       filtered = filtered.filter(r => r.remediation_strategy === selectedRemediation && r.model_name === selectedModel);
       filtered.sort((a, b) => a.corruption_severity - b.corruption_severity);
    } else if (compareMode === 'model') {
       filtered = filtered.filter(r => r.remediation_strategy === selectedRemediation && r.corruption_severity.toString() === selectedSeverity);
    } else if (compareMode === 'remediation') {
       filtered = filtered.filter(r => r.model_name === selectedModel && r.corruption_severity.toString() === selectedSeverity);
    }

    return filtered.map(r => {
      const b = (r.baseline?.ml_evaluation?.metrics as any)?.[metric] || 0;
      const c = (r.corrupted?.ml_evaluation?.metrics as any)?.[metric] || 0;
      const rem = (r.remediated?.ml_evaluation?.metrics as any)?.[metric] || 0;
      
      // Documented Formula: Recovery = (Remediated - Corrupted) / (Baseline - Corrupted)
      // Cap at 1.0 (100%) and 0.0 (0%) for clean display, but show actual if needed.
      // We will show raw percentages.
      const diffBase = b - c;
      const diffRem = rem - c;
      let recoveryScore = 'N/A';
      
      if (Math.abs(diffBase) > 0.0001) {
        const score = diffRem / diffBase;
        recoveryScore = `${(score * 100).toFixed(1)}%`;
      } else if (Math.abs(b - rem) < 0.0001) {
        recoveryScore = '100.0%'; // Uncorrupted or perfectly recovered
      }

      let label = '';
      if (compareMode === 'severity') label = `Severity ${(r.corruption_severity * 100).toFixed(0)}%`;
      if (compareMode === 'model') label = r.model_name.replace('_', ' ').toUpperCase();
      if (compareMode === 'remediation') label = r.remediation_strategy;

      return {
        id: r.research_run_id,
        label,
        b: b.toFixed(4),
        c: c.toFixed(4),
        rem: rem.toFixed(4),
        recoveryScore
      };
    });
  }, [datasetRuns, compareMode, selectedProblem, selectedSeverity, selectedRemediation, selectedModel, metric]);

  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-gray-200 shadow-sm">
        <Loader2 size={32} className="text-blue-600 animate-spin mb-4" />
        <p className="text-sm text-gray-500">Loading comprehensive experiment data...</p>
      </div>
    );
  }

  if (error || runs.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-dashed border-gray-300 shadow-sm">
        <div className="w-12 h-12 bg-gray-50 rounded-full flex items-center justify-center mb-4 border border-gray-100">
          <AlertCircle className="text-gray-400" size={24} />
        </div>
        <h3 className="text-lg font-medium text-gray-900 mb-2">Insufficient Data for Comparison</h3>
        <p className="text-sm text-gray-500 mb-6 text-center max-w-sm">
          {error || 'You need multiple successful research runs to perform cross-experiment comparisons.'}
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6 animate-in fade-in duration-500 pb-12">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Research Comparisons</h2>
          <p className="text-sm text-gray-500 mt-1">Cross-experiment analysis of severity, models, and remediations</p>
        </div>
      </div>

      {/* Configuration */}
      <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm space-y-4">
        <div className="flex flex-wrap gap-4 items-end">
          
          <div className="flex-1 min-w-[150px]">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Analysis Mode</label>
            <select 
              value={compareMode} 
              onChange={e => setCompareMode(e.target.value as any)}
              className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-blue-50/30 font-medium focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="severity">Severity Analysis</option>
              <option value="model">Model Comparison</option>
              <option value="remediation">Remediation Comparison</option>
            </select>
          </div>

          <div className="flex-1 min-w-[150px]">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Metric</label>
            <select 
              value={metric} 
              onChange={e => setMetric(e.target.value)}
              className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-gray-50 focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="accuracy">Accuracy</option>
              <option value="f1_score">F1 Score</option>
              <option value="precision">Precision</option>
              <option value="recall">Recall</option>
              <option value="roc_auc">ROC AUC</option>
            </select>
          </div>

          <div className="flex-1 min-w-[150px]">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Dataset</label>
            <select 
              value={selectedDataset} 
              onChange={e => setSelectedDataset(e.target.value)}
              className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {datasets.map(d => <option key={d} value={d}>{d}</option>)}
            </select>
          </div>

          <div className="flex-1 min-w-[150px]">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">DQ Problem</label>
            <select 
              value={selectedProblem} 
              onChange={e => setSelectedProblem(e.target.value)}
              className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {problems.map(d => <option key={d} value={d}>{d}</option>)}
            </select>
          </div>
        </div>

        <div className="flex flex-wrap gap-4 items-end pt-2 border-t border-gray-100">
          
          {compareMode !== 'severity' && (
            <div className="flex-1 min-w-[150px]">
              <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Severity Filter</label>
              <select 
                value={selectedSeverity} 
                onChange={e => setSelectedSeverity(e.target.value)}
                className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                {severities.map(d => <option key={d} value={d}>{(parseFloat(d)*100).toFixed(0)}%</option>)}
              </select>
            </div>
          )}

          {compareMode !== 'remediation' && (
            <div className="flex-1 min-w-[150px]">
              <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Remediation Filter</label>
              <select 
                value={selectedRemediation} 
                onChange={e => setSelectedRemediation(e.target.value)}
                className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                {remediations.map(d => <option key={d} value={d}>{d}</option>)}
              </select>
            </div>
          )}

          {compareMode !== 'model' && (
            <div className="flex-1 min-w-[150px]">
              <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Model Filter</label>
              <select 
                value={selectedModel} 
                onChange={e => setSelectedModel(e.target.value)}
                className="w-full text-sm border border-gray-300 rounded-md px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                {models.map(d => <option key={d} value={d}>{d.replace('_', ' ').toUpperCase()}</option>)}
              </select>
            </div>
          )}
        </div>
      </div>

      {chartData.length === 0 ? (
        <div className="bg-white p-12 rounded-xl border border-dashed border-gray-300 flex items-center justify-center text-center">
          <div>
            <AlertCircle size={24} className="text-gray-400 mx-auto mb-2" />
            <p className="text-sm text-gray-500">No matching experiments found for this configuration.</p>
          </div>
        </div>
      ) : (
        <>
          {/* Chart */}
          <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm flex flex-col">
            <div className="flex items-center gap-2 mb-6">
              <LineChartIcon className="text-blue-600" size={20} />
              <h3 className="font-semibold text-gray-800 text-lg">
                {compareMode === 'severity' && 'Performance by Severity Level'}
                {compareMode === 'model' && 'Performance by Model Architecture'}
                {compareMode === 'remediation' && 'Performance by Remediation Strategy'}
              </h3>
            </div>
            
            <div className="w-full h-80 min-h-[300px]">
              <ResponsiveContainer width="100%" height="100%">
                {compareMode === 'severity' ? (
                  <LineChart data={chartData} margin={{ top: 5, right: 10, left: -20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E7EB" />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} domain={[0, 1]} />
                    <Tooltip cursor={{ fill: '#F3F4F6' }} contentStyle={{ borderRadius: '8px', border: '1px solid #E5E7EB' }} />
                    <Legend iconType="circle" wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
                    <Line type="monotone" dataKey="Baseline" stroke="#3B82F6" strokeWidth={2} strokeDasharray="5 5" />
                    <Line type="monotone" dataKey="Corrupted" stroke="#EF4444" strokeWidth={2} />
                    <Line type="monotone" dataKey="Remediated" stroke="#10B981" strokeWidth={2} />
                  </LineChart>
                ) : (
                  <BarChart data={chartData} margin={{ top: 5, right: 10, left: -20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E7EB" />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 12, fill: '#6B7280' }} axisLine={false} tickLine={false} domain={[0, 1]} />
                    <Tooltip cursor={{ fill: '#F3F4F6' }} contentStyle={{ borderRadius: '8px', border: '1px solid #E5E7EB' }} />
                    <Legend iconType="circle" wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
                    <Bar dataKey="Baseline" fill="#3B82F6" radius={[2, 2, 0, 0]} />
                    <Bar dataKey="Corrupted" fill="#EF4444" radius={[2, 2, 0, 0]} />
                    <Bar dataKey="Remediated" fill="#10B981" radius={[2, 2, 0, 0]} />
                  </BarChart>
                )}
              </ResponsiveContainer>
            </div>

            <div className="mt-4 bg-blue-50/50 p-3 rounded-lg border border-blue-100 flex gap-3 text-sm text-gray-600">
              <Info className="text-blue-500 shrink-0 mt-0.5" size={16} />
              <p>These visualizations summarize measured model performance across experimental conditions. They do not establish causality beyond the experimental design.</p>
            </div>
          </div>

          {/* Remediation Effectiveness / Recovery Measurement */}
          <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden flex flex-col">
            <div className="px-6 py-4 border-b border-gray-100 bg-gray-50/50">
              <h3 className="font-semibold text-gray-800 text-sm">Remediation Effectiveness / Recovery Measurement</h3>
              <p className="text-xs text-gray-500 mt-1">Derived display calculation: <code>(Remediated - Corrupted) / (Baseline - Corrupted)</code></p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left whitespace-nowrap">
                <thead className="text-xs text-gray-500 bg-white uppercase border-b border-gray-100">
                  <tr>
                    <th className="px-6 py-3 font-medium">
                      {compareMode === 'severity' && 'Severity Level'}
                      {compareMode === 'model' && 'Model Architecture'}
                      {compareMode === 'remediation' && 'Remediation Strategy'}
                    </th>
                    <th className="px-6 py-3 font-medium text-blue-700">Baseline</th>
                    <th className="px-6 py-3 font-medium text-red-700">Corrupted</th>
                    <th className="px-6 py-3 font-medium text-green-700">Remediated</th>
                    <th className="px-6 py-3 font-medium text-gray-900">Recovery Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-100">
                  {recoveryData.map(row => (
                    <tr key={row.label} className="hover:bg-gray-50">
                      <td className="px-6 py-3 font-medium text-gray-900">{row.label}</td>
                      <td className="px-6 py-3 text-gray-700 font-mono">{row.b}</td>
                      <td className="px-6 py-3 text-gray-700 font-mono">{row.c}</td>
                      <td className="px-6 py-3 text-gray-700 font-mono">{row.rem}</td>
                      <td className="px-6 py-3">
                        <span className={`font-mono font-medium px-2 py-0.5 rounded ${
                          row.recoveryScore === 'N/A' ? 'bg-gray-100 text-gray-600' : 
                          row.recoveryScore.startsWith('-') ? 'bg-red-100 text-red-700' : 'bg-green-100 text-green-700'
                        }`}>
                          {row.recoveryScore}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
