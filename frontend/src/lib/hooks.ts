import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { useSearchParams } from 'react-router'
import type { Meta } from './types'

export interface Async<T> {
  data: T | null
  error: string | null
  loading: boolean
  retry: () => void
}

/** Load data for `key`. The previous result stays visible while a new key loads. */
export function useAsync<T>(load: () => Promise<T>, key: string): Async<T> {
  const [state, setState] = useState<{ data: T | null; error: string | null; key: string | null }>({
    data: null,
    error: null,
    key: null,
  })
  const [attempt, setAttempt] = useState(0)
  const current = `${key}#${attempt}`
  useEffect(() => {
    let active = true
    load().then(
      (data) => active && setState({ data, error: null, key: current }),
      (e: Error) => active && setState({ data: null, error: e.message, key: current }),
    )
    return () => {
      active = false
    }
    // `load` is a fresh closure on every render; `key` identifies the request.
  }, [current])
  const retry = useCallback(() => setAttempt((n) => n + 1), [])
  return { data: state.data, error: state.error, loading: state.key !== current, retry }
}

export const MetaContext = createContext<Meta | null>(null)

export function useMeta(): Meta {
  const meta = useContext(MetaContext)
  if (!meta) throw new Error('MetaContext is missing')
  return meta
}

/** Selected engine and model live in the URL, so views can be linked and survive reloads. */
export function useSelection() {
  const meta = useMeta()
  const [params, setParams] = useSearchParams()
  const requested = params.get('model')
  const model = meta.models.some((m) => m.id === requested) ? requested! : meta.selected_model
  const engineParam = Number(params.get('engine'))
  const engine = Number.isInteger(engineParam) && engineParam > 0 ? engineParam : 1
  const update = (key: string, value: string) =>
    setParams(
      (previous) => {
        const next = new URLSearchParams(previous)
        next.set(key, value)
        return next
      },
      { replace: true },
    )
  return {
    engine,
    model,
    modelLabel: meta.models.find((m) => m.id === model)!.label,
    setEngine: (id: number) => update('engine', String(id)),
    setModel: (id: string) => update('model', id),
  }
}

export function useTheme() {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme ?? 'light')
  const toggle = () => {
    const next = theme === 'dark' ? 'light' : 'dark'
    document.documentElement.dataset.theme = next
    try {
      localStorage.setItem('theme', next)
    } catch {
      // Storage can be blocked; the choice then lasts until reload.
    }
    setTheme(next)
  }
  return { theme, toggle }
}
