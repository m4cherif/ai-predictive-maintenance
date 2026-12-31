import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { App } from '../App'
import { ChartSection } from '../components/ui'
import { clearCache } from '../lib/api'
import type { EngineRow } from '../lib/types'
import { FleetTable } from '../pages/FleetOverview'

const row = (engine_id: number, rul: number, extra: Partial<EngineRow> = {}): EngineRow => ({
  engine_id,
  observed_cycles: 100 + engine_id,
  predicted_rul: rul,
  rul_low: rul - 5,
  rul_high: rul + 5,
  anomaly_score: 0.4,
  anomaly_persistent: false,
  risk_band: 'low',
  escalated: false,
  ...extra,
})
const engines = [
  row(1, 110),
  row(2, 12, { risk_band: 'critical', anomaly_persistent: true }),
  row(12, 45, { risk_band: 'high' }),
]
const order = () =>
  screen
    .getAllByRole('button', { name: /^Engine \d+/ })
    .map((b) => Number(b.textContent!.replace('Engine ', '')))

describe('FleetTable', () => {
  it('sorts by predicted RUL first and reverses on click', async () => {
    render(<FleetTable engines={engines} onSelect={() => {}} />)
    expect(order()).toEqual([2, 12, 1])
    const header = screen.getByRole('columnheader', { name: /Predicted RUL/ })
    expect(header).toHaveAttribute('aria-sort', 'ascending')
    await userEvent.click(within(header).getByRole('button'))
    expect(order()).toEqual([1, 12, 2])
  })

  it('filters by number, status and anomaly', async () => {
    render(<FleetTable engines={engines} onSelect={() => {}} />)
    await userEvent.type(screen.getByRole('searchbox'), 'engine 2')
    expect(order()).toEqual([2, 12])
    await userEvent.click(screen.getByRole('checkbox'))
    expect(order()).toEqual([2])
    await userEvent.selectOptions(screen.getByRole('combobox'), 'low')
    expect(screen.getByText('No engines match these filters.')).toBeVisible()
  })

  it('reports the chosen engine once', async () => {
    const onSelect = vi.fn()
    render(<FleetTable engines={engines} onSelect={onSelect} />)
    await userEvent.click(screen.getByRole('button', { name: 'Engine 12' }))
    expect(onSelect).toHaveBeenCalledExactlyOnceWith(12)
  })
})

it('ChartSection offers its data as a table', async () => {
  render(
    <ChartSection title="Demo" table={{ head: ['A', 'B'], rows: [['x', 1]] }}>
      <p>chart</p>
    </ChartSection>,
  )
  expect(screen.queryByRole('table')).toBeNull()
  await userEvent.click(screen.getByRole('button', { name: 'Show table: Demo' }))
  expect(screen.getByRole('table')).toHaveTextContent('x')
})

describe('App without a backend', () => {
  beforeEach(() => clearCache())

  it('shows an actionable message and can retry', async () => {
    const fetchMock = vi.fn().mockRejectedValue(new TypeError('down'))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    expect(await screen.findByRole('alert')).toHaveTextContent('python -m turbofan_pdm serve')
    await userEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2))
    vi.unstubAllGlobals()
  })

  it('surfaces structured API errors for missing artifacts', async () => {
    const body = { error: { code: 'artifacts_unavailable', message: 'Trained artifacts not found.' } }
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(body), {
          status: 503,
          headers: { 'content-type': 'application/json' },
        }),
      ),
    )
    render(<App />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Trained artifacts not found.')
    vi.unstubAllGlobals()
  })
})
