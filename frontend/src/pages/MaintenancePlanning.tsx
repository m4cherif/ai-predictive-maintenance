import { Download, Plus, RotateCcw, Trash2 } from 'lucide-react'
import { useDeferredValue, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'
import { Columns } from '../components/charts'
import {
  BandTag,
  ChartSection,
  Figures,
  Loaded,
  ModelSelect,
  Notice,
  PageHeader,
  Section,
  TableScroll,
} from '../components/ui'
import { api, IS_STATIC } from '../lib/api'
import { download, fixed, integer } from '../lib/format'
import { useAsync, useMeta, useSelection } from '../lib/hooks'
import { planCsv, rulesError } from '../lib/planner'
import type { Rules } from '../lib/types'

type NumericRule = Exclude<keyof Rules, 'escalate_on_anomaly'>

const FIELDS: { title: string; fields: [NumericRule, string, number, number][] }[] = [
  {
    title: 'Risk thresholds (predicted RUL, cycles)',
    fields: [
      ['critical_rul', 'Critical up to', 0, 500],
      ['high_rul', 'High up to', 0, 500],
      ['medium_rul', 'Medium up to', 0, 500],
    ],
  },
  {
    title: 'Capacity',
    fields: [
      ['capacity_per_period', 'Engines per period', 1, 100],
      ['period_cycles', 'Period length (cycles)', 1, 200],
      ['safety_margin_cycles', 'Safety margin (cycles)', 0, 100],
    ],
  },
  {
    title: 'Hours per inspection',
    fields: [
      ['hours_critical', 'Critical', 0, 1000],
      ['hours_high', 'High', 0, 1000],
      ['hours_medium', 'Medium', 0, 1000],
    ],
  },
]

function NumberInput({
  label,
  value,
  min,
  max,
  onChange,
}: {
  label: string
  value: number
  min: number
  max: number
  onChange: (value: number) => void
}) {
  // Keep the raw text so that clearing the field while typing is possible.
  const [text, setText] = useState(String(value))
  const number = Number(text)
  const valid = text.trim() !== '' && number >= min && number <= max
  if (valid && number !== value) setText(String(value)) // rules were reset from outside
  return (
    <label className="grid gap-1 text-sm">
      <span className="text-muted">{label}</span>
      <input
        type="number"
        inputMode="decimal"
        className="control w-full tabular-nums"
        min={min}
        max={max}
        value={text}
        aria-invalid={!valid}
        onChange={(e) => {
          setText(e.target.value)
          const next = Number(e.target.value)
          if (e.target.value.trim() !== '' && next >= min && next <= max) onChange(next)
        }}
        onBlur={() => !valid && setText(String(value))}
      />
    </label>
  )
}

interface Saved {
  id: number
  name: string
  rules: Rules
}

export function MaintenancePlanning() {
  const meta = useMeta()
  const defaults = meta.maintenance_defaults
  const { model } = useSelection()
  const navigate = useNavigate()
  const { search } = useLocation()
  const [rules, setRules] = useState<Rules>(defaults)
  const [scenarios, setScenarios] = useState<Saved[]>([
    { id: 1, name: 'Default rules', rules: defaults },
    {
      id: 2,
      name: 'Double capacity',
      rules: { ...defaults, capacity_per_period: defaults.capacity_per_period * 2 },
    },
    { id: 3, name: 'Ignore anomalies', rules: { ...defaults, escalate_on_anomaly: false } },
  ])
  const [name, setName] = useState('')
  const error = rulesError(rules)
  const [lastValid, setLastValid] = useState(rules)
  if (!error && rules !== lastValid) setLastValid(rules)
  const active = useDeferredValue(lastValid)
  const plan = useAsync(() => api.plan(model, active), `${model}|${JSON.stringify(active)}`)
  const comparison = useAsync(
    () =>
      Promise.all(
        scenarios.map(async (s) => ({ ...s, summary: (await api.plan(model, s.rules)).summary })),
      ),
    `${model}|${JSON.stringify(scenarios)}`,
  )
  const set = (key: keyof Rules, value: number | boolean) =>
    setRules((now) => ({ ...now, [key]: value }))

  return (
    <>
      <PageHeader title="Maintenance planning" actions={<ModelSelect />}>
        A ranked inspection queue built from predicted RUL and anomaly indicators.
      </PageHeader>
      <div className="grid gap-5">
        <Notice tone="warn" title="Illustrative assumptions.">
          Thresholds, capacity and hours are examples to explore, not aviation standards. Do not use
          this queue for real maintenance decisions.
        </Notice>
        <div className="grid items-start gap-5 xl:grid-cols-[340px_minmax(0,1fr)]">
          <Section
            title="Planning rules"
            note={IS_STATIC ? 'Rules are applied in your browser.' : 'Rules are applied by the API.'}
            actions={
              <button
                type="button"
                className="btn !h-8 !px-2.5 !text-[13px]"
                onClick={() => setRules(defaults)}
              >
                <RotateCcw size={15} aria-hidden /> Reset
              </button>
            }
          >
            <div className="grid gap-5">
              {FIELDS.map((group) => (
                <fieldset key={group.title}>
                  <legend className="mb-2 text-sm font-semibold">{group.title}</legend>
                  <div className="grid grid-cols-3 items-end gap-3">
                    {group.fields.map(([key, label, min, max]) => (
                      <NumberInput
                        key={key}
                        label={label}
                        value={rules[key]}
                        min={min}
                        max={max}
                        onChange={(v) => set(key, v)}
                      />
                    ))}
                  </div>
                </fieldset>
              ))}
              <label className="flex items-start gap-2 text-sm">
                <input
                  type="checkbox"
                  className="mt-0.5 size-4 accent-[var(--accent)]"
                  checked={rules.escalate_on_anomaly}
                  onChange={(e) => set('escalate_on_anomaly', e.target.checked)}
                />
                Raise low and medium status by one level when an anomaly is persistent
              </label>
              {error && (
                <p role="alert" className="text-sm font-medium text-[var(--critical)]">
                  {error} The plan still shows the last valid rules.
                </p>
              )}
            </div>
          </Section>

          <Loaded state={plan}>
            {(data) => (
              <div className="grid gap-5">
                <Figures
                  items={[
                    {
                      label: 'Engines to inspect',
                      value: integer(data.summary.queued),
                      detail: `${data.summary.band_counts.low} low-status engines not queued`,
                    },
                    {
                      label: 'Planning periods',
                      value: integer(data.summary.periods),
                      detail: `${data.assumptions.period_cycles} cycles each`,
                    },
                    {
                      label: 'Inspection workload',
                      value: `${integer(data.summary.total_hours)} h`,
                    },
                    {
                      label: 'Slot too late',
                      value: integer(data.summary.at_risk),
                      detail: 'Predicted RUL less margin ends before the slot does',
                    },
                  ]}
                />
                <ChartSection
                  title="Workload by planning period"
                  table={{
                    head: ['Period', 'Engines', 'Hours', 'Slot too late'],
                    rows: data.periods.map((p) => [p.period, p.engines, p.hours, p.at_risk]),
                  }}
                >
                  {data.periods.length ? (
                    <Columns
                      data={data.periods}
                      x="period"
                      y="hours"
                      xName="Planning period"
                      yName="Hours"
                      label="Inspection hours by period"
                    />
                  ) : (
                    <p className="text-muted">No engines need inspection under these rules.</p>
                  )}
                </ChartSection>
              </div>
            )}
          </Loaded>
        </div>

        <Loaded state={plan}>
          {(data) => (
            <Section
              title="Inspection queue"
              note="Ordered by status, then predicted RUL, and assigned to periods up to capacity."
              actions={
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!data.items.length}
                  onClick={() => download('inspection_plan.csv', planCsv(data))}
                >
                  <Download size={16} aria-hidden /> Export CSV
                </button>
              }
            >
              <TableScroll label="Inspection queue" maxHeight={520}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th className="num">Rank</th>
                      <th>Engine</th>
                      <th>Status</th>
                      <th className="num">Predicted RUL</th>
                      <th>Raised by anomaly</th>
                      <th className="num">Period</th>
                      <th className="num">Complete within</th>
                      <th className="num">Hours</th>
                      <th>Slot</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.items.map((i) => (
                      <tr key={i.engine_id}>
                        <td className="num">{i.rank}</td>
                        <td>
                          <button
                            type="button"
                            className="whitespace-nowrap font-medium text-accent hover:underline"
                            onClick={() => {
                              const params = new URLSearchParams(search)
                              params.set('engine', String(i.engine_id))
                              navigate({ pathname: '/rul', search: params.toString() })
                            }}
                          >
                            Engine {i.engine_id}
                          </button>
                        </td>
                        <td>
                          <BandTag band={i.risk_band} />
                        </td>
                        <td className="num">{fixed(i.predicted_rul)}</td>
                        <td>{i.escalated ? 'Yes' : 'No'}</td>
                        <td className="num">{i.period}</td>
                        <td className="num whitespace-nowrap">{i.due_cycle} cycles</td>
                        <td className="num">{i.hours}</td>
                        <td className={`whitespace-nowrap ${i.at_risk ? 'font-semibold' : ''}`}>
                          {i.at_risk ? 'Too late' : 'In time'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </TableScroll>
            </Section>
          )}
        </Loaded>

        <Section
          title="Scenario comparison"
          note="Save the current rules to compare them on the same predictions."
          actions={
            <form
              className="flex flex-wrap gap-2"
              onSubmit={(e) => {
                e.preventDefault()
                if (error || scenarios.length >= 6) return
                const id = Math.max(0, ...scenarios.map((s) => s.id)) + 1
                setScenarios([
                  ...scenarios,
                  { id, name: name.trim() || `Scenario ${id}`, rules },
                ])
                setName('')
              }}
            >
              <input
                aria-label="Scenario name"
                placeholder="Scenario name"
                maxLength={60}
                className="control w-44"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
              <button
                type="submit"
                className="btn"
                disabled={Boolean(error) || scenarios.length >= 6}
              >
                <Plus size={16} aria-hidden /> Save current rules
              </button>
            </form>
          }
        >
          <Loaded state={comparison}>
            {(rows) => (
              <TableScroll label="Scenario comparison">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Scenario</th>
                      <th className="num">Capacity</th>
                      <th className="num">Critical</th>
                      <th className="num">High</th>
                      <th className="num">Medium</th>
                      <th className="num">To inspect</th>
                      <th className="num">Periods</th>
                      <th className="num">Hours</th>
                      <th className="num">Slot too late</th>
                      <th>
                        <span className="sr-only">Remove</span>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((s) => (
                      <tr key={s.id}>
                        <td className="font-medium">{s.name}</td>
                        <td className="num whitespace-nowrap">
                          {s.rules.capacity_per_period} per {s.rules.period_cycles} cycles
                        </td>
                        <td className="num">{s.summary.band_counts.critical}</td>
                        <td className="num">{s.summary.band_counts.high}</td>
                        <td className="num">{s.summary.band_counts.medium}</td>
                        <td className="num">{s.summary.queued}</td>
                        <td className="num">{s.summary.periods}</td>
                        <td className="num">{integer(s.summary.total_hours)}</td>
                        <td className="num font-semibold">{s.summary.at_risk}</td>
                        <td>
                          <button
                            type="button"
                            className="rounded p-1.5 text-muted hover:bg-raised hover:text-ink"
                            aria-label={`Remove ${s.name}`}
                            onClick={() => setScenarios(scenarios.filter((x) => x.id !== s.id))}
                          >
                            <Trash2 size={16} aria-hidden />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {!rows.length && (
                  <p className="p-4 text-muted">No scenarios saved. Save the current rules above.</p>
                )}
              </TableScroll>
            )}
          </Loaded>
        </Section>
      </div>
    </>
  )
}
