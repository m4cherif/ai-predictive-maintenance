import { useState } from 'react'
import { TimeSeries } from '../components/charts'
import {
  BandTag,
  ChartSection,
  EngineSelect,
  Field,
  Figures,
  Legend,
  Loaded,
  ModelSelect,
  PageHeader,
  Section,
  TableScroll,
} from '../components/ui'
import { api } from '../lib/api'
import { fixed, signed } from '../lib/format'
import { useAsync, useMeta, useSelection } from '../lib/hooks'
import { mean, rolling } from '../lib/stats'
import type { SensorHistory } from '../lib/types'

const DEFAULT_SENSORS = ['s4', 's11', 's12', 's15']

function SensorCharts({
  history,
  selected,
  window,
  showRaw,
  showReference,
}: {
  history: SensorHistory
  selected: string[]
  window: number
  showRaw: boolean
  showReference: boolean
}) {
  const { sensors } = useMeta()
  return (
    <div className="grid gap-5 xl:grid-cols-2">
      {selected.map((id) => {
        const info = sensors.find((s) => s.id === id)!
        const values = history.sensors[id]!
        const stats = rolling(values, window)
        const data = values.map((raw, i) => ({
          cycle: history.cycles[i]!,
          raw,
          mean: stats[i]!.mean,
          band: [stats[i]!.mean - stats[i]!.std, stats[i]!.mean + stats[i]!.std],
        }))
        const digits = Math.max(...values) < 100 ? 3 : 1
        return (
          <ChartSection
            key={id}
            title={`${info.symbol}: ${info.description}`}
            note={`Sensor ${id.slice(1)}, ${info.unit === '–' ? 'dimensionless' : info.unit}`}
            table={{
              head: ['Cycle', 'Reading', `Mean (${window})`, 'Rolling SD'],
              rows: data.map((d, i) => [
                d.cycle,
                fixed(d.raw, digits),
                fixed(d.mean, digits),
                fixed(stats[i]!.std, digits + 1),
              ]),
            }}
          >
            <Legend
              items={[
                { label: `Rolling mean ± 1 SD (${window} cycles)`, color: 'var(--series-1)' },
                ...(showRaw ? [{ label: 'Reading', color: 'var(--axis)' }] : []),
                ...(showReference
                  ? [{ label: 'Early-life average', color: 'var(--muted)', dashed: true }]
                  : []),
              ]}
            />
            <TimeSeries
              label={`${info.symbol} over observed cycles`}
              data={data}
              x="cycle"
              unit={info.unit === '–' ? info.symbol : info.unit}
              digits={digits}
              height={230}
              band={{ key: 'band', label: 'Mean ± 1 SD', color: 'var(--series-1)' }}
              reference={
                showReference
                  ? { y: history.reference[id]!.mean, label: 'Early-life average' }
                  : undefined
              }
              lines={[
                ...(showRaw
                  ? [{ key: 'raw', label: 'Reading', color: 'var(--axis)', width: 1.25 }]
                  : []),
                { key: 'mean', label: 'Rolling mean', color: 'var(--series-1)' },
              ]}
            />
          </ChartSection>
        )
      })}
    </div>
  )
}

function Indicators({ history }: { history: SensorHistory }) {
  const { sensors } = useMeta()
  const rows = sensors
    .map((s) => {
      const values = history.sensors[s.id]!
      const ref = history.reference[s.id]!
      const z = (part: number[]) => (mean(part) - ref.mean) / ref.std
      return { ...s, first: z(values.slice(0, 10)), last: z(values.slice(-10)) }
    })
    .sort((a, b) => Math.abs(b.last) - Math.abs(a.last))
  return (
    <TableScroll label="Degradation indicators">
      <table className="data-table">
        <thead>
          <tr>
            <th>Sensor</th>
            <th>Measurement</th>
            <th className="num">First 10 cycles</th>
            <th className="num">Last 10 cycles</th>
            <th className="num">Shift</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id}>
              <td className="font-medium">{r.symbol}</td>
              <td>{r.description}</td>
              <td className="num">{signed(r.first)}</td>
              <td className="num">{signed(r.last)}</td>
              <td className="num font-medium">{signed(r.last - r.first)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </TableScroll>
  )
}

export function EngineExplorer() {
  const { engine, model } = useSelection()
  const meta = useMeta()
  const available = meta.sensors.map((s) => s.id)
  const [selected, setSelected] = useState(() => {
    const defaults = DEFAULT_SENSORS.filter((s) => available.includes(s))
    return defaults.length ? defaults : available.slice(0, 4)
  })
  const [window, setWindow] = useState(10)
  const [showRaw, setShowRaw] = useState(true)
  const [showReference, setShowReference] = useState(true)
  const fleet = useAsync(() => api.engines(model), model)
  const history = useAsync(() => api.sensors(engine), String(engine))

  const toggle = (id: string) =>
    setSelected((now) =>
      available.filter((s) => (s === id ? !now.includes(id) : now.includes(s))),
    )

  return (
    <>
      <PageHeader
        title="Engine explorer"
        actions={
          <>
            <EngineSelect ids={fleet.data?.engines.map((e) => e.engine_id) ?? []} />
            <ModelSelect />
          </>
        }
      >
        Observed sensor readings for one engine. Rolling statistics look backwards only.
      </PageHeader>
      <div className="grid gap-5">
        <Loaded state={fleet}>
          {({ engines }) => {
            const row = engines.find((e) => e.engine_id === engine)
            if (!row) return <p>Engine {engine} is not in this fleet. Choose another engine.</p>
            return (
              <Figures
                items={[
                  { label: 'Observed cycles', value: row.observed_cycles },
                  {
                    label: 'Predicted RUL',
                    value: `${fixed(row.predicted_rul, 0)} cycles`,
                    detail: `Likely ${fixed(row.rul_low, 0)}–${fixed(row.rul_high, 0)}`,
                  },
                  { label: 'Status', value: <BandTag band={row.risk_band} /> },
                  {
                    label: 'Anomaly score',
                    value: fixed(row.anomaly_score, 3),
                    detail: row.anomaly_persistent ? 'Persistent anomaly' : 'No persistent anomaly',
                  },
                ]}
              />
            )
          }}
        </Loaded>
        <Section
          title="Chart options"
          note="Sensors that stay constant in FD001 carry no information and are not listed."
        >
          <fieldset>
            <legend className="mb-2 text-sm text-muted">Sensors</legend>
            <div className="flex flex-wrap gap-2">
              {meta.sensors.map((s) => {
                const on = selected.includes(s.id)
                return (
                  <button
                    key={s.id}
                    type="button"
                    aria-pressed={on}
                    title={s.description}
                    onClick={() => toggle(s.id)}
                    className={`btn !h-9 !px-3 ${on ? '!border-accent !bg-accent-soft text-accent' : ''}`}
                  >
                    {s.symbol}
                  </button>
                )
              })}
            </div>
          </fieldset>
          <div className="mt-4 flex flex-wrap items-end gap-x-6 gap-y-3">
            <Field label="Rolling window">
              <select
                className="control"
                value={window}
                onChange={(e) => setWindow(Number(e.target.value))}
              >
                {[5, 10, 20, 30].map((w) => (
                  <option key={w} value={w}>
                    {w} cycles
                  </option>
                ))}
              </select>
            </Field>
            {(
              [
                ['Show readings', showRaw, setShowRaw],
                ['Show early-life average', showReference, setShowReference],
              ] as const
            ).map(([label, value, set]) => (
              <label key={label} className="flex h-[38px] items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  className="size-4 accent-[var(--accent)]"
                  checked={value}
                  onChange={(e) => set(e.target.checked)}
                />
                {label}
              </label>
            ))}
          </div>
        </Section>
        <Loaded state={history}>
          {(data) => (
            <div className="grid gap-5">
              {selected.length ? (
                <SensorCharts
                  history={data}
                  selected={selected}
                  window={window}
                  showRaw={showRaw}
                  showReference={showReference}
                />
              ) : (
                <p className="panel p-6 text-center text-muted">
                  Select at least one sensor to see its history.
                </p>
              )}
              <Section
                title="Degradation indicators"
                note={`Average reading in standard deviations from the early-life reference (first ${meta.anomaly.reference_cycles} cycles of training engines). A large shift means the sensor has moved away from typical healthy values.`}
              >
                <Indicators history={data} />
              </Section>
            </div>
          )}
        </Loaded>
      </div>
    </>
  )
}
