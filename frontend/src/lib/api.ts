import { buildPlan } from './planner'
import type {
  AnomalyHistory,
  AnomalyRanking,
  DatasetInfo,
  EngineList,
  Explanation,
  FleetSummary,
  GlobalExplanation,
  Meta,
  Performance,
  Plan,
  PredictionHistory,
  Rules,
  SensorHistory,
} from './types'

export const IS_STATIC = import.meta.env.MODE === 'static'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message)
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch {
    throw new ApiError(
      IS_STATIC
        ? 'The precomputed demo files could not be loaded.'
        : 'The API is not reachable. Start it with: python -m turbofan_pdm serve',
      0,
    )
  }
  const isJson = response.headers.get('content-type')?.includes('json')
  if (!response.ok || !isJson) {
    const body = isJson ? await response.json().catch(() => null) : null
    const detail = body?.error?.details?.[0]?.message
    const fallback = IS_STATIC
      ? 'Precomputed demo files are missing. Run: python -m turbofan_pdm export'
      : `The API returned an unexpected response (${response.status}).`
    throw new ApiError(detail ?? body?.error?.message ?? fallback, response.status)
  }
  return response.json() as Promise<T>
}

// GET responses never change while the page is open, so each is fetched once.
const cache = new Map<string, Promise<unknown>>()

function get<T>(route: string, staticFile = route): Promise<T> {
  const url = IS_STATIC ? `./demo${staticFile}.json` : `/api/v1${route}`
  let entry = cache.get(url)
  if (!entry) {
    entry = request<T>(url)
    entry.catch(() => cache.delete(url)) // allow retry after a failure
    cache.set(url, entry)
  }
  return entry as Promise<T>
}

export function clearCache() {
  cache.clear()
}

const q = encodeURIComponent

export const api = {
  meta: () => get<Meta>('/meta'),
  dataset: () => get<DatasetInfo>('/dataset'),
  engines: (model: string) =>
    get<EngineList>(`/engines?model=${q(model)}`, `/engines/by-model/${model}`),
  fleetSummary: (model: string) =>
    get<FleetSummary>(`/fleet/summary?model=${q(model)}`, `/fleet/summary/${model}`),
  sensors: (id: number) => get<SensorHistory>(`/engines/${id}/sensors`),
  predictions: (id: number) => get<PredictionHistory>(`/engines/${id}/predictions`),
  anomalies: (id: number) => get<AnomalyHistory>(`/engines/${id}/anomalies`),
  explanation: (id: number) => get<Explanation>(`/engines/${id}/explanation`),
  globalExplanation: () => get<GlobalExplanation>('/explanations/global'),
  anomalyRanking: () => get<AnomalyRanking>('/anomalies'),
  performance: () => get<Performance>('/models/performance'),
  /** Planning is a rule, not a model. The static demo applies it in the browser. */
  plan: async (model: string, rules: Rules): Promise<Plan> => {
    if (IS_STATIC) return buildPlan((await api.engines(model)).engines, rules)
    return request<Plan>('/api/v1/maintenance/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, rules }),
    })
  },
}
