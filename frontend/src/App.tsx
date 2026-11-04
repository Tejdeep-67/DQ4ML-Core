import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import Layout from './components/Layout';
import OverviewPage from './pages/OverviewPage';
import DatasetPage from './pages/DatasetPage';
import ExperimentPage from './pages/ExperimentPage';
import HistoryPage from './pages/HistoryPage';
import ResultsPage from './pages/ResultsPage';
import AnalysisPage from './pages/AnalysisPage';
import ComparePage from './pages/ComparePage';
import { AppProvider } from './context/AppContext';

function App() {
  return (
    <AppProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<Layout />}>
            <Route index element={<OverviewPage />} />
            <Route path="dataset" element={<DatasetPage />} />
            <Route path="experiment" element={<ExperimentPage />} />
            <Route path="results" element={<ResultsPage />} />
            <Route path="analysis" element={<AnalysisPage />} />
            <Route path="compare" element={<ComparePage />} />
            <Route path="history" element={<HistoryPage />} />
            {/* Fallback */}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AppProvider>
  );
}

export default App;
