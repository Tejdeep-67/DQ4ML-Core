import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { AlertCircle, Lock, Loader2, Play, Settings2 } from 'lucide-react';
import { useAppContext } from '../context/AppContext';
import { apiClient } from '../api/client';

export default function ExperimentPage() {
  const { fileId, fileName, profile } = useAppContext();
  const navigate = useNavigate();

  const [options, setOptions] = useState({
    corruptions: [] as string[],
    remediations: [] as string[],
    models: [] as string[]
  });
  const [isLoadingOptions, setIsLoadingOptions] = useState(true);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Form State
  const [targetColumn, setTargetColumn] = useState('');
  const [corruptionType, setCorruptionType] = useState('None');
  const [corruptionSeverity, setCorruptionSeverity] = useState(0.1);
  const [remediationStrategy, setRemediationStrategy] = useState('None');
  const [modelName, setModelName] = useState('');
  const [randomSeed, setRandomSeed] = useState(42);

  // Fetch options on mount
  useEffect(() => {
    if (!profile) return;
    
    // Default target column to the last categorical column or just the last column
    const allCols = [...(profile.columns.numerical || []), ...(profile.columns.categorical || [])];
    if (allCols.length > 0) {
      setTargetColumn(allCols[allCols.length - 1]);
    }

    const fetchOptions = async () => {
      try {
        const [corrRes, remRes, modRes] = await Promise.all([
          apiClient.get('/corruptions'),
          apiClient.get('/remediations'),
          apiClient.get('/models')
        ]);
        
        setOptions({
          corruptions: corrRes.data.options,
          remediations: remRes.data.options,
          models: modRes.data.options
        });
        
        if (modRes.data.options.length > 0) {
          setModelName(modRes.data.options[0]);
        }
      } catch (err) {
        console.error(err);
        setError('Failed to load experiment options from the server.');
      } finally {
        setIsLoadingOptions(false);
      }
    };
    
    fetchOptions();
  }, [profile]);

  // Derived Remediation Options based on Corruption Type
  const getValidRemediations = () => {
    if (corruptionType === 'MissingValues') {
      return options.remediations.filter(r => ['None', 'mean', 'median', 'knn'].includes(r));
    }
    if (corruptionType === 'Outliers') {
      return options.remediations.filter(r => ['None', 'iqr', 'z-score', 'isolation_forest'].includes(r));
    }
    if (corruptionType === 'ClassImbalance') {
      return options.remediations.filter(r => ['None', 'random_oversampling', 'random_undersampling', 'smote'].includes(r));
    }
    return ['None'];
  };

  // Auto-reset remediation if corruption changes and current remediation becomes invalid
  useEffect(() => {
    const valid = getValidRemediations();
    if (!valid.includes(remediationStrategy)) {
      setRemediationStrategy('None');
    }
  }, [corruptionType]);

  const handleSubmit = async () => {
    if (!fileId || !fileName) return;
    
    setIsSubmitting(true);
    setError(null);
    
    try {
      const payload = {
        file_id: fileId,
        dataset_name: fileName,
        target_column: targetColumn,
        corruption_type: corruptionType,
        corruption_severity: corruptionSeverity,
        remediation_strategy: remediationStrategy,
        model_name: modelName,
        random_seed: randomSeed
      };
      
      const response = await apiClient.post('/experiment', payload);
      const result = response.data;
      
      if (result.experiment_status === 'FAILED') {
        throw new Error(result.error_message || 'Experiment execution failed.');
      }
      
      // Navigate to Results page with URL parameter
      navigate(`/results?run_id=${result.research_run_id}`, { state: { result } });
      
    } catch (err: any) {
      console.error(err);
      setError(err.response?.data?.detail || err.message || 'An unexpected error occurred during execution.');
    } finally {
      setIsSubmitting(false);
    }
  };

  if (!profile || !fileId || !fileName) {
    return (
      <div className="flex flex-col items-center justify-center h-96 bg-white rounded-xl border border-dashed border-gray-300 shadow-sm">
        <div className="w-12 h-12 bg-gray-50 rounded-full flex items-center justify-center mb-4 border border-gray-100">
          <Lock className="text-gray-400" size={24} />
        </div>
        <h3 className="text-lg font-medium text-gray-900 mb-2">No Dataset Selected</h3>
        <p className="text-sm text-gray-500 mb-6 text-center max-w-sm leading-relaxed">
          You must upload and profile a dataset before configuring a research experiment.
        </p>
        <button 
          onClick={() => navigate('/dataset')}
          className="bg-blue-600 text-white px-5 py-2.5 rounded-lg font-medium text-sm hover:bg-blue-700 transition-colors shadow-sm"
        >
          Go to Dataset
        </button>
      </div>
    );
  }

  const allColumns = [...(profile.columns.numerical || []), ...(profile.columns.categorical || [])];
  const validRemediations = getValidRemediations();
  
  const isFormValid = targetColumn && corruptionType && remediationStrategy && modelName;

  return (
    <div className="space-y-6 animate-in fade-in duration-500">
      <div className="flex justify-between items-end">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Experiment Configuration</h2>
          <p className="text-sm text-gray-500 mt-1">Design your data quality research run</p>
        </div>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg flex items-start gap-3">
          <AlertCircle size={20} className="mt-0.5 shrink-0" />
          <p className="text-sm leading-relaxed">{error}</p>
        </div>
      )}

      {isLoadingOptions ? (
        <div className="bg-white p-12 rounded-xl border border-gray-200 shadow-sm flex flex-col items-center justify-center">
          <Loader2 size={32} className="text-blue-600 animate-spin mb-4" />
          <p className="text-sm text-gray-500">Loading configuration options...</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
          {/* Left Column: Configuration Forms */}
          <div className="xl:col-span-2 space-y-6">
            
            {/* Target Variable */}
            <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
              <h3 className="text-sm font-semibold text-gray-900 flex items-center gap-2 mb-4">
                <Settings2 size={16} className="text-gray-400" />
                Target Variable
              </h3>
              <div>
                <label className="block text-xs font-medium text-gray-700 mb-1">Select Target Column</label>
                <select 
                  value={targetColumn} 
                  onChange={(e) => setTargetColumn(e.target.value)}
                  disabled={isSubmitting}
                  className="w-full sm:w-1/2 p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                >
                  <option value="">-- Select Target --</option>
                  {allColumns.map(col => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
                <p className="text-xs text-gray-500 mt-2">The column the machine learning model will attempt to predict.</p>
              </div>
            </div>

            {/* Quality Degradation */}
            <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
              <h3 className="text-sm font-semibold text-gray-900 mb-4">1. Data Quality Degradation</h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
                <div>
                  <label className="block text-xs font-medium text-gray-700 mb-1">Corruption Type</label>
                  <select 
                    value={corruptionType} 
                    onChange={(e) => setCorruptionType(e.target.value)}
                    disabled={isSubmitting}
                    className="w-full p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                  >
                    {options.corruptions.map(opt => (
                      <option key={opt} value={opt}>{opt === 'None' ? 'None (Baseline only)' : opt}</option>
                    ))}
                  </select>
                  <p className="text-xs text-gray-500 mt-2">
                    {corruptionType === 'MissingValues' && "Injects NaN values randomly across features."}
                    {corruptionType === 'Outliers' && "Multiplies random instances by extreme scaling factors."}
                    {corruptionType === 'ClassImbalance' && "Drops minority class instances."}
                    {corruptionType === 'None' && "Leaves dataset perfectly clean."}
                  </p>
                </div>
                
                <div className={corruptionType === 'None' ? 'opacity-40' : ''}>
                  <label className="block text-xs font-medium text-gray-700 mb-1 flex justify-between">
                    <span>Severity</span>
                    <span className="text-blue-600 font-semibold">{(corruptionSeverity * 100).toFixed(0)}%</span>
                  </label>
                  <input 
                    type="range" 
                    min="0.01" 
                    max="0.99" 
                    step="0.01"
                    value={corruptionSeverity}
                    onChange={(e) => setCorruptionSeverity(parseFloat(e.target.value))}
                    disabled={isSubmitting || corruptionType === 'None'}
                    className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-blue-600 disabled:cursor-not-allowed"
                  />
                  <p className="text-xs text-gray-500 mt-2">Determines the rate or intensity of the corruption.</p>
                </div>
              </div>
            </div>

            {/* Remediation Strategy */}
            <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
              <h3 className="text-sm font-semibold text-gray-900 mb-4">2. Remediation Strategy</h3>
              <div>
                <label className="block text-xs font-medium text-gray-700 mb-1">Algorithmic Fix</label>
                <select 
                  value={remediationStrategy} 
                  onChange={(e) => setRemediationStrategy(e.target.value)}
                  disabled={isSubmitting || corruptionType === 'None'}
                  className="w-full sm:w-1/2 p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                >
                  {validRemediations.map(opt => (
                    <option key={opt} value={opt}>{opt}</option>
                  ))}
                </select>
                <p className="text-xs text-gray-500 mt-2">
                  The strategy the system will use to attempt recovery of the corrupted signal. 
                  Options adapt based on chosen corruption.
                </p>
              </div>
            </div>

            {/* Machine Learning Model */}
            <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm">
              <h3 className="text-sm font-semibold text-gray-900 mb-4">3. Machine Learning Model</h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
                <div>
                  <label className="block text-xs font-medium text-gray-700 mb-1">Model Architecture</label>
                  <select 
                    value={modelName} 
                    onChange={(e) => setModelName(e.target.value)}
                    disabled={isSubmitting}
                    className="w-full p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                  >
                    {options.models.map(opt => (
                      <option key={opt} value={opt}>{opt.replace('_', ' ').toUpperCase()}</option>
                    ))}
                  </select>
                </div>
                
                <div>
                  <label className="block text-xs font-medium text-gray-700 mb-1">Random Seed (Reproducibility)</label>
                  <input 
                    type="number"
                    value={randomSeed}
                    onChange={(e) => setRandomSeed(parseInt(e.target.value) || 42)}
                    disabled={isSubmitting}
                    className="w-full p-2 border border-gray-300 rounded-md text-sm bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Right Column: Summary & Execution */}
          <div className="space-y-6">
            <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm sticky top-8">
              <h3 className="text-sm font-semibold text-gray-900 mb-4 border-b border-gray-100 pb-3">Experiment Summary</h3>
              
              <div className="space-y-4 mb-8">
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-1">Dataset</span>
                  <span className="block text-sm font-medium text-gray-900 truncate" title={fileName}>{fileName}</span>
                </div>
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-1">Target</span>
                  <span className="block text-sm font-medium text-gray-900">{targetColumn || 'Not Selected'}</span>
                </div>
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-1">Corruption</span>
                  <span className="block text-sm font-medium text-gray-900">
                    {corruptionType} {corruptionType !== 'None' && `(${(corruptionSeverity * 100).toFixed(0)}%)`}
                  </span>
                </div>
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-1">Remediation</span>
                  <span className="block text-sm font-medium text-gray-900">{remediationStrategy}</span>
                </div>
                <div>
                  <span className="block text-xs text-gray-500 uppercase tracking-wider mb-1">Model</span>
                  <span className="block text-sm font-medium text-gray-900">{modelName.replace('_', ' ').toUpperCase()}</span>
                </div>
              </div>

              <div className="pt-4 border-t border-gray-100">
                <button
                  onClick={handleSubmit}
                  disabled={!isFormValid || isSubmitting}
                  className="w-full flex items-center justify-center gap-2 bg-blue-600 text-white px-4 py-3 rounded-lg font-medium hover:bg-blue-700 transition-colors focus:ring-4 focus:ring-blue-500/20 disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {isSubmitting ? (
                    <>
                      <Loader2 size={18} className="animate-spin" />
                      Executing Run...
                    </>
                  ) : (
                    <>
                      <Play size={18} />
                      Run Research Pipeline
                    </>
                  )}
                </button>
                <p className="text-xs text-center text-gray-500 mt-3">
                  Executes grouped Baseline, Corrupted, and Remediated workflows.
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
