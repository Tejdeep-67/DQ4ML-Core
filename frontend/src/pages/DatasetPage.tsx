import { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { useNavigate } from 'react-router-dom';
import { UploadCloud, CheckCircle2, AlertCircle, ArrowRight, Loader2 } from 'lucide-react';
import { useAppContext } from '../context/AppContext';
import { apiClient } from '../api/client';

export default function DatasetPage() {
  const { fileName, profile, setDatasetInfo, clearDatasetInfo } = useAppContext();
  const navigate = useNavigate();
  
  const [isUploading, setIsUploading] = useState(false);
  const [isProfiling, setIsProfiling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  // Need local state for target column if we want to support it, but standard profile might not need it initially
  // The API allows target_col as an optional parameter.

  const onDrop = useCallback(async (acceptedFiles: File[]) => {
    const file = acceptedFiles[0];
    if (!file) return;

    if (!file.name.endsWith('.csv')) {
      setError('Please upload a valid CSV file.');
      return;
    }

    setIsUploading(true);
    setError(null);
    clearDatasetInfo();

    const formData = new FormData();
    formData.append('file', file);

    try {
      // 1. Upload
      const uploadRes = await apiClient.post('/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      const newFileId = uploadRes.data.file_id;
      const newFileName = uploadRes.data.filename;

      // 2. Profile
      setIsUploading(false);
      setIsProfiling(true);
      
      const profileRes = await apiClient.get(`/profile/${newFileId}`);
      
      setDatasetInfo(newFileId, newFileName, profileRes.data);
      
    } catch (err: any) {
      console.error(err);
      setError(err.response?.data?.detail || err.message || 'An error occurred during upload or profiling.');
    } finally {
      setIsUploading(false);
      setIsProfiling(false);
    }
  }, [setDatasetInfo, clearDatasetInfo]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({ 
    onDrop,
    accept: {
      'text/csv': ['.csv']
    },
    maxFiles: 1
  });

  return (
    <div className="space-y-6">
      <div className="flex justify-between items-end">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Dataset Configuration</h2>
          <p className="text-sm text-gray-500 mt-1">Upload a tabular CSV dataset to begin</p>
        </div>
        {profile && (
          <button 
            onClick={() => navigate('/experiment')}
            className="flex items-center gap-2 bg-blue-600 text-white px-4 py-2 rounded-md text-sm font-medium hover:bg-blue-700 transition-colors shadow-sm"
          >
            Configure Experiment <ArrowRight size={16} />
          </button>
        )}
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-md flex items-start gap-3">
          <AlertCircle size={20} className="mt-0.5 shrink-0" />
          <p className="text-sm">{error}</p>
        </div>
      )}

      {/* Upload Area */}
      {!profile && !isProfiling && (
        <div 
          {...getRootProps()} 
          className={`border-2 border-dashed rounded-xl p-12 text-center cursor-pointer transition-all duration-200 ${
            isDragActive ? 'border-blue-500 bg-blue-50' : 'border-gray-300 bg-white hover:border-gray-400 hover:bg-gray-50'
          }`}
        >
          <input {...getInputProps()} />
          <div className="flex justify-center mb-4">
            {isUploading ? (
              <Loader2 size={48} className="text-blue-500 animate-spin" />
            ) : (
              <UploadCloud size={48} className={isDragActive ? 'text-blue-500' : 'text-gray-400'} />
            )}
          </div>
          <h3 className="text-lg font-medium text-gray-900 mb-1">
            {isUploading ? 'Uploading Dataset...' : 'Drag & drop your CSV here'}
          </h3>
          <p className="text-sm text-gray-500">
            {isUploading ? 'Please wait while we process the file.' : 'or click to browse from your computer'}
          </p>
        </div>
      )}

      {/* Profiling State */}
      {isProfiling && (
        <div className="bg-white border border-gray-200 rounded-xl p-12 text-center shadow-sm">
          <div className="flex justify-center mb-4">
            <Loader2 size={40} className="text-blue-600 animate-spin" />
          </div>
          <h3 className="text-lg font-medium text-gray-900">Profiling Dataset...</h3>
          <p className="text-sm text-gray-500 mt-2">Analyzing columns, missing values, and distributions.</p>
        </div>
      )}

      {/* Profile Results */}
      {profile && !isProfiling && (
        <div className="space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-500">
          <div className="bg-white border border-green-200 bg-green-50/30 rounded-lg p-4 flex items-center justify-between shadow-sm">
            <div className="flex items-center gap-3">
              <div className="bg-green-100 text-green-700 p-2 rounded-full">
                <CheckCircle2 size={20} />
              </div>
              <div>
                <h4 className="text-sm font-semibold text-gray-900">{fileName}</h4>
                <p className="text-xs text-gray-500">Successfully loaded and profiled</p>
              </div>
            </div>
            <button 
              onClick={clearDatasetInfo}
              className="text-sm text-gray-500 hover:text-gray-700 font-medium"
            >
              Upload different file
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="bg-white p-5 rounded-lg border border-gray-200 shadow-sm flex flex-col justify-center">
              <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Total Rows</span>
              <span className="text-2xl font-bold text-gray-900">{profile.shape.rows.toLocaleString()}</span>
            </div>
            <div className="bg-white p-5 rounded-lg border border-gray-200 shadow-sm flex flex-col justify-center">
              <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Total Columns</span>
              <span className="text-2xl font-bold text-gray-900">{profile.shape.columns}</span>
            </div>
            <div className="bg-white p-5 rounded-lg border border-gray-200 shadow-sm flex flex-col justify-center">
              <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Missing Values</span>
              <span className="text-2xl font-bold text-gray-900">{profile.missing_values.total_missing.toLocaleString()}</span>
            </div>
            <div className="bg-white p-5 rounded-lg border border-gray-200 shadow-sm flex flex-col justify-center">
              <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">Duplicates</span>
              <span className="text-2xl font-bold text-gray-900">{profile.duplicates.toLocaleString()}</span>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white rounded-lg border border-gray-200 shadow-sm overflow-hidden">
              <div className="px-5 py-4 border-b border-gray-100 bg-gray-50/50">
                <h3 className="font-semibold text-gray-800 text-sm">Numerical Columns ({profile.columns.numerical.length})</h3>
              </div>
              <div className="p-0 max-h-64 overflow-y-auto">
                <table className="w-full text-sm text-left">
                  <thead className="text-xs text-gray-500 bg-gray-50 uppercase sticky top-0">
                    <tr>
                      <th className="px-5 py-3 font-medium">Column</th>
                      <th className="px-5 py-3 font-medium">Missing %</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-100">
                    {profile.columns.numerical.length > 0 ? (
                      profile.columns.numerical.map(col => (
                        <tr key={col} className="hover:bg-gray-50">
                          <td className="px-5 py-3 font-medium text-gray-700">{col}</td>
                          <td className="px-5 py-3 text-gray-600">
                            {profile.missing_values.percentages[col]?.toFixed(1) || '0.0'}%
                          </td>
                        </tr>
                      ))
                    ) : (
                      <tr><td colSpan={2} className="px-5 py-4 text-center text-gray-500">No numerical columns found</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bg-white rounded-lg border border-gray-200 shadow-sm overflow-hidden">
              <div className="px-5 py-4 border-b border-gray-100 bg-gray-50/50">
                <h3 className="font-semibold text-gray-800 text-sm">Categorical Columns ({profile.columns.categorical.length})</h3>
              </div>
              <div className="p-0 max-h-64 overflow-y-auto">
                <table className="w-full text-sm text-left">
                  <thead className="text-xs text-gray-500 bg-gray-50 uppercase sticky top-0">
                    <tr>
                      <th className="px-5 py-3 font-medium">Column</th>
                      <th className="px-5 py-3 font-medium">Missing %</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-100">
                    {profile.columns.categorical.length > 0 ? (
                      profile.columns.categorical.map(col => (
                        <tr key={col} className="hover:bg-gray-50">
                          <td className="px-5 py-3 font-medium text-gray-700">{col}</td>
                          <td className="px-5 py-3 text-gray-600">
                            {profile.missing_values.percentages[col]?.toFixed(1) || '0.0'}%
                          </td>
                        </tr>
                      ))
                    ) : (
                      <tr><td colSpan={2} className="px-5 py-4 text-center text-gray-500">No categorical columns found</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {(profile.target_distribution || Object.keys(profile.numerical_statistics).length > 0) && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Target Distribution */}
              {profile.target_distribution && (
                <div className="bg-white rounded-lg border border-gray-200 shadow-sm overflow-hidden">
                  <div className="px-5 py-4 border-b border-gray-100 bg-gray-50/50">
                    <h3 className="font-semibold text-gray-800 text-sm">Target Distribution</h3>
                  </div>
                  <div className="p-5 flex flex-wrap gap-4">
                    {Object.entries(profile.target_distribution).map(([cls, count]) => (
                      <div key={cls} className="bg-blue-50 border border-blue-100 rounded-md px-4 py-2 flex items-center justify-between min-w-[140px]">
                        <span className="font-medium text-blue-900">{cls}</span>
                        <span className="font-bold text-blue-700">{count as number}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Outlier Statistics (Simple preview) */}
              {Object.keys(profile.numerical_statistics).length > 0 && (
                <div className="bg-white rounded-lg border border-gray-200 shadow-sm overflow-hidden">
                  <div className="px-5 py-4 border-b border-gray-100 bg-gray-50/50">
                    <h3 className="font-semibold text-gray-800 text-sm">Numerical Ranges (Min / Max)</h3>
                  </div>
                  <div className="p-0 max-h-64 overflow-y-auto">
                    <table className="w-full text-sm text-left">
                      <thead className="text-xs text-gray-500 bg-gray-50 uppercase sticky top-0">
                        <tr>
                          <th className="px-5 py-3 font-medium">Column</th>
                          <th className="px-5 py-3 font-medium">Min</th>
                          <th className="px-5 py-3 font-medium">Max</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-100">
                        {Object.entries(profile.numerical_statistics).slice(0, 5).map(([col, stats]) => (
                          <tr key={col} className="hover:bg-gray-50">
                            <td className="px-5 py-3 font-medium text-gray-700">{col}</td>
                            <td className="px-5 py-3 text-gray-600">{stats?.min != null ? Number(stats.min).toFixed(2) : '-'}</td>
                            <td className="px-5 py-3 text-gray-600">{stats?.max != null ? Number(stats.max).toFixed(2) : '-'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
