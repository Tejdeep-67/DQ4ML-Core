import { lazy, Suspense } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { Loading } from "./components/ui";
import { MetaProvider } from "./lib/meta";
import ControlledExperiments from "./pages/ControlledExperiments";

const QualityChecks = lazy(() => import("./pages/QualityChecks"));
const Datasets = lazy(() => import("./pages/Datasets"));
const DatasetDetail = lazy(() => import("./pages/DatasetDetail"));
const NewExperiment = lazy(() => import("./pages/NewExperiment"));
const Results = lazy(() => import("./pages/Results"));
const Analysis = lazy(() => import("./pages/Analysis"));
const History = lazy(() => import("./pages/History"));
const Compare = lazy(() => import("./pages/Compare"));
const Methodology = lazy(() => import("./pages/Methodology"));
const Overview = lazy(() => import("./pages/Overview"));
const NotFound = lazy(() => import("./pages/NotFound"));

export default function App() {
  return (
    <MetaProvider>
      <BrowserRouter>
        <Suspense fallback={<div className="mx-auto max-w-6xl px-6"><Loading /></div>}>
          <Routes>
            <Route element={<Layout />}>
              <Route index element={<ControlledExperiments />} />
              <Route path="quality" element={<QualityChecks />} />
              <Route path="history" element={<History />} />
              <Route path="methodology" element={<Methodology />} />
              <Route path="experiments/:id" element={<Results />} />
              <Route path="experiments/:id/analysis" element={<Analysis />} />
              <Route path="datasets" element={<Datasets />} />
              <Route path="datasets/:id" element={<DatasetDetail />} />
              <Route path="experiment/new" element={<NewExperiment />} />
              <Route path="compare" element={<Compare />} />
              <Route path="overview" element={<Overview />} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Routes>
        </Suspense>
      </BrowserRouter>
    </MetaProvider>
  );
}
