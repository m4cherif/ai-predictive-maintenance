import { ArrowDown, ArrowUp, ChevronsUpDown, Search } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router'
import { Columns } from '../components/charts'
import {
  BAND_LABEL,
  BandTag,
  ChartSection,
  Figures,
  Loaded,
  ModelSelect,
  PageHeader,
  Section,
  TableScroll,
} from '../components/ui'
import { api } from '../lib/api'
import { fixed, integer, percent, signed } from '../lib/format'
import { useAsync, useMeta, useSelection } from '../lib/hooks'
import { BANDS } from '../lib/planner'
import type { Band, EngineRow, FleetSummary } from '../lib/types'

type SortKey = 'engine_id' | 'observed_cycles' | 'predicted_rul' | 'anomaly_score' | 'risk_band'

const COLUMNS: { key: SortKey; label: string; numeric: boolean }[] = [
  { key: 'engine_id', label: 'Engine', numeric: false },
  { key: 'risk_band', label: 'Status', numeric: false },
  { key: 'predicted_rul', label: 'Predicted RUL', numeric: true },
  { key: 'observed_cycles', label: 'Observed cycles', numeric: true },
  { key: 'anomaly_score', label: 'Anomaly score', numeric: true },
]

export function sortEngines(rows: EngineRow[], key: SortKey, ascending: boolean): EngineRow[] {
  const value = (r: EngineRow) => (key === 'risk_band' ? BANDS.indexOf(r.risk_band) : r[key])
  return [...rows].sort(
    (a, b) => (value(a) - value(b)) * (ascending ? 1 : -1) || a.engine_id - b.engine_id,
  )
}

export function FleetTable({
  engines,
  onSelect,
}: {
  engines: EngineRow[]
  onSelect: (id: number) => void
}) {
  const [query, setQuery] = useState('')
  const [band, setBand] = useState<Band | 'all'>('all')
  const [anomalousOnly, setAnomalousOnly] = useState(false)
  const [sort, setSort] = useState<{ key: SortKey; ascending: boolean }>({
    key: 'predicted_rul',
    ascending: true,
  })
  const rows = useMemo(() => {
    const id = query.trim().replace(/^engine\s*/i, '')
    const filtered = engines.filter(
      (e) =>
        (!id || String(e.engine_id).includes(id)) &&
        (band === 'all' || e.risk_band === band) &&
        (!anomalousOnly || e.anomaly_persistent),
    )
    return sortEngines(filtered, sort.key, sort.ascending)
  }, [engines, query, band, anomalousOnly, sort])

  return (
    <>
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <div className="relative">
          <Search
            size={16}
            aria-hidden
            className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted"
          />
          <input
            type="search"
            aria-label="Search by engine number"
            placeholder="Engine number"
            className="control w-44 !pl-9"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <select
          aria-label="Filter by status"
          className="control"
          value={band}
          onChange={(e) => setBand(e.target.value as Band | 'all')}
        >
          <option value="all">All statuses</option>
          {BANDS.map((b) => (
            <option key={b} value={b}>
              {BAND_LABEL[b]}
            </option>
          ))}
        </select>
        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            className="size-4 accent-[var(--accent)]"
            checked={anomalousOnly}
            onChange={(e) => setAnomalousOnly(e.target.checked)}
          />
          Persistent anomaly only
        </label>
        <p role="status" className="ml-auto text-sm text-muted">
          {rows.length} of {engines.length} engines
        </p>
      </div>
      <TableScroll label="Fleet table" maxHeight={560}>
        <table className="data-table">
          <thead>
            <tr>
              {COLUMNS.map((c) => {
                const active = sort.key === c.key
                const Icon = active ? (sort.ascending ? ArrowUp : ArrowDown) : ChevronsUpDown
                return (
                  <th
                    key={c.key}
                    className={c.numeric ? 'num' : ''}
                    aria-sort={active ? (sort.ascending ? 'ascending' : 'descending') : 'none'}
                  >
                    <button
                      type="button"
                      className="inline-flex items-center gap-1 font-semibold hover:text-ink"
                      onClick={() =>
                        setSort({ key: c.key, ascending: active ? !sort.ascending : true })
                      }
                    >
                      {c.label} <Icon size={14} aria-hidden />
                    </button>
                  </th>
                )
              })}
              <th className="num">Likely range</th>
              <th>Persistent anomaly</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((e) => (
              <tr
                key={e.engine_id}
                className="cursor-pointer hover:bg-raised"
                onClick={() => onSelect(e.engine_id)}
              >
                <td>
                  <button
                    type="button"
                    className="whitespace-nowrap font-medium text-accent underline-offset-2 hover:underline"
                    onClick={(event) => {
                      event.stopPropagation()
                      onSelect(e.engine_id)
                    }}
                  >
                    Engine {e.engine_id}
                  </button>
                </td>
                <td>
                  <BandTag band={e.risk_band} />
                </td>
                <td className="num font-medium">{fixed(e.predicted_rul)}</td>
                <td className="num">{e.observed_cycles}</td>
                <td className="num">{fixed(e.anomaly_score, 3)}</td>
                <td className="num whitespace-nowrap">
                  {fixed(e.rul_low, 0)}–{fixed(e.rul_high, 0)}
                </td>
                <td>{e.anomaly_persistent ? 'Yes' : 'No'}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {!rows.length && (
          <p className="p-6 text-center text-muted">No engines match these filters.</p>
        )}
      </TableScroll>
    </>
  )
}

function StatusBreakdown({ summary }: { summary: FleetSummary }) {
  const { maintenance_defaults: rules } = useMeta()
  const range: Record<Band, string> = {
    critical: `up to ${rules.critical_rul} cycles`,
    high: `up to ${rules.high_rul} cycles`,
    medium: `up to ${rules.medium_rul} cycles`,
    low: `above ${rules.medium_rul} cycles`,
  }
  return (
    <ul className="grid gap-4">
      {BANDS.map((band) => {
        const count = summary.band_counts[band]
        return (
          <li key={band}>
            <div className="flex items-center justify-between gap-3 text-sm">
              <span className="flex flex-wrap items-center gap-x-2">
                <BandTag band={band} />
                <span className="text-muted">{range[band]}</span>
              </span>
              <span className="font-semibold tabular-nums">{count}</span>
            </div>
            <div className="mt-1.5 h-2 rounded-full bg-line">
              <div
                className="h-2 rounded-full"
                style={{
                  width: percent(count / summary.engines, 1),
                  background: `var(--${band})`,
                }}
              />
            </div>
          </li>
        )
      })}
    </ul>
  )
}

export function FleetOverview() {
  const { model, modelLabel } = useSelection()
  const meta = useMeta()
  const navigate = useNavigate()
  const { search } = useLocation()
  const state = useAsync(
    async () => ({
      summary: await api.fleetSummary(model),
      engines: (await api.engines(model)).engines,
      ranking: await api.anomalyRanking(),
    }),
    model,
  )
  const open = (id: number) => {
    const params = new URLSearchParams(search)
    params.set('engine', String(id))
    navigate({ pathname: '/engine', search: params.toString() })
  }
  const symbol = (id: string) => meta.sensors.find((s) => s.id === id)?.symbol ?? id

  return (
    <>
      <PageHeader title="Fleet overview" actions={<ModelSelect />}>
        Every test engine at its last observed cycle. Status bands use illustrative thresholds.
      </PageHeader>
      <Loaded state={state}>
        {({ summary, engines, ranking }) => {
          const priorities = [...engines]
            .sort(
              (a, b) =>
                BANDS.indexOf(a.risk_band) - BANDS.indexOf(b.risk_band) ||
                a.predicted_rul - b.predicted_rul,
            )
            .slice(0, 6)
          const bins = summary.rul_histogram.map((b) => ({
            range: `${b.from}–${b.to}`,
            engines: b.engines,
          }))
          const urgent = summary.band_counts.critical + summary.band_counts.high
          return (
            <div className="grid gap-5">
              <Figures
                items={[
                  { label: 'Engines monitored', value: integer(summary.engines) },
                  {
                    label: 'Median predicted RUL',
                    value: `${fixed(summary.median_predicted_rul, 0)} cycles`,
                    detail: modelLabel,
                  },
                  {
                    label: 'Critical or high status',
                    value: integer(urgent),
                    detail: `${summary.band_counts.critical} critical`,
                  },
                  {
                    label: 'Persistent anomalies',
                    value: integer(summary.persistent_anomalies),
                    detail: `${meta.anomaly.persistence_min} of last ${meta.anomaly.persistence_window} cycles flagged`,
                  },
                ]}
              />
              <div className="grid gap-5 xl:grid-cols-[3fr_2fr]">
                <ChartSection
                  title="Predicted RUL distribution"
                  note={
                    meta.models.find((m) => m.id === model)?.rul_cap
                      ? `The model is trained on RUL capped at ${meta.models.find((m) => m.id === model)!.rul_cap}, so healthy engines collect near that value.`
                      : undefined
                  }
                  table={{
                    head: ['Predicted RUL (cycles)', 'Engines'],
                    rows: bins.map((b) => [b.range, b.engines]),
                  }}
                >
                  <Columns
                    data={bins}
                    x="range"
                    y="engines"
                    xName="Predicted RUL (cycles)"
                    yName="Engines"
                    labels
                    label="Histogram of predicted RUL"
                  />
                </ChartSection>
                <Section title="Engine status">
                  <StatusBreakdown summary={summary} />
                </Section>
              </div>
              <div className="grid gap-5 xl:grid-cols-2">
                <Section
                  title="Inspection priorities"
                  note="Highest status first, then lowest predicted RUL."
                  actions={
                    <Link
                      className="text-sm text-accent underline underline-offset-2"
                      to={{ pathname: '/maintenance', search }}
                    >
                      Open planning
                    </Link>
                  }
                >
                  <table className="data-table">
                    <tbody>
                      {priorities.map((e) => (
                        <tr key={e.engine_id}>
                          <td className="!pl-0">
                            <button
                              type="button"
                              className="font-medium text-accent hover:underline"
                              onClick={() => open(e.engine_id)}
                            >
                              Engine {e.engine_id}
                            </button>
                          </td>
                          <td>
                            <BandTag band={e.risk_band} />
                          </td>
                          <td className="num !pr-0">{fixed(e.predicted_rul)} cycles</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Section>
                <Section
                  title="Most unusual sensor patterns"
                  note="Statistical deviation from early-life behaviour, not a confirmed fault."
                  actions={
                    <Link
                      className="text-sm text-accent underline underline-offset-2"
                      to={{ pathname: '/anomalies', search }}
                    >
                      Open anomalies
                    </Link>
                  }
                >
                  <table className="data-table">
                    <tbody>
                      {ranking.engines.slice(0, 6).map((e) => (
                        <tr key={e.engine_id}>
                          <td className="!pl-0">
                            <button
                              type="button"
                              className="font-medium text-accent hover:underline"
                              onClick={() => open(e.engine_id)}
                            >
                              Engine {e.engine_id}
                            </button>
                          </td>
                          <td>
                            {symbol(e.top_sensor)} {signed(e.top_deviation)} SD
                          </td>
                          <td className="num !pr-0">score {fixed(e.latest_score, 3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Section>
              </div>
              <Section title="All engines" note="Select an engine to open its sensor history.">
                <FleetTable engines={engines} onSelect={open} />
              </Section>
            </div>
          )
        }}
      </Loaded>
    </>
  )
}
