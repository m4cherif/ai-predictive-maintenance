import { HashRouter, Link, Route, Routes } from 'react-router'
import { Layout } from './components/Layout'
import { Loaded } from './components/ui'
import { api } from './lib/api'
import { MetaContext, useAsync } from './lib/hooks'
import { AnomalyDetection } from './pages/AnomalyDetection'
import { EngineExplorer } from './pages/EngineExplorer'
import { FleetOverview } from './pages/FleetOverview'
import { MaintenancePlanning } from './pages/MaintenancePlanning'
import { Methodology } from './pages/Methodology'
import { ModelPerformance } from './pages/ModelPerformance'
import { RulPrediction } from './pages/RulPrediction'

export function App() {
  const meta = useAsync(api.meta, 'meta')
  if (!meta.data)
    return (
      <main className="mx-auto max-w-2xl p-6">
        <h1 className="mb-4 text-xl font-semibold">Aircraft Engine Predictive Maintenance</h1>
        <Loaded state={meta}>{() => null}</Loaded>
      </main>
    )
  return (
    <MetaContext.Provider value={meta.data}>
      <HashRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<FleetOverview />} />
            <Route path="engine" element={<EngineExplorer />} />
            <Route path="rul" element={<RulPrediction />} />
            <Route path="anomalies" element={<AnomalyDetection />} />
            <Route path="maintenance" element={<MaintenancePlanning />} />
            <Route path="performance" element={<ModelPerformance />} />
            <Route path="methodology" element={<Methodology />} />
            <Route
              path="*"
              element={
                <p>
                  This page does not exist.{' '}
                  <Link to="/" className="text-accent underline">
                    Go to the fleet overview
                  </Link>
                </p>
              }
            />
          </Route>
        </Routes>
      </HashRouter>
    </MetaContext.Provider>
  )
}
