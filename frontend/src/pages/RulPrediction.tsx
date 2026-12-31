import { useState } from 'react'
import { HBars, TimeSeries } from '../components/charts'
import {
  ChartSection,
  EngineSelect,
  Figures,
  Legend,
  Loaded,
  ModelSelect,
  PageHeader,
  Section,
} from '../components/ui'
import { api, IS_STATIC } from '../lib/api'
import { fixed, signed } from '../lib/format'
import { useAsync, useMeta, useSelection } from '../lib/hooks'
import type { SensorInfo } from '../lib/types'

// Colour follows the model, not its position in the current selection.
const MODEL_COLOR: Record<string, string> = {
  xgboost: 'var(--series-1)',
  random_forest: 'var(--series-2)',
  lstm: 'var(--series-3)',
  ridge: 'var(--series-4)',
  median: 'var(--series-5)',
}

export function featureName(source: string, statistic: string | null, sensors: SensorInfo[]) {
  const named: Record<string, string> = {
    cycle: 'Operating cycle',
    setting_1: 'Setting 1 (altitude)',
    setting_2: 'Setting 2 (Mach)',
  }
  const base = named[source] ?? sensors.find((s) => s.id === source)?.symbol ?? source
  if (!statistic || statistic === 'current value') return base
  const short: Record<string, string> = {
    'rolling mean': 'mean',
    'rolling standard deviation': 'SD',
    'rolling minimum': 'min',
    'rolling maximum': 'max',
    'change since previous cycle': 'delta',
    'rolling linear trend per cycle': 'trend',
    "rolling mean minus the engine's own early-life mean": 'drift',
  }
  return `${base} ${short[statistic] ?? statistic}`
}

export function RulPrediction() {
  const { engine, model, modelLabel } = useSelection()
  const meta = useMeta()
  const [compare, setCompare] = useState(false)
  const fleet = useAsync(() => api.engines(model), model)
  const predictions = useAsync(() => api.predictions(engine), String(engine))
  const explanation = useAsync(() => api.explanation(engine), String(engine))
  const globals = useAsync(api.globalExplanation, 'global')
  const cap = meta.models.find((m) => m.id === model)?.rul_cap
  const explained = meta.models.find((m) => m.id === meta.explained_model)!.label
  const shown = compare
    ? meta.models.filter((m) => m.id !== 'median')
    : meta.models.filter((m) => m.id === model)

  return (
    <>
      <PageHeader
        title="RUL prediction"
        actions={
          <>
            <EngineSelect ids={fleet.data?.engines.map((e) => e.engine_id) ?? []} />
            <ModelSelect />
          </>
        }
      >
        Remaining useful life (RUL) is the number of cycles left before the simulated engine fails.
      </PageHeader>
      <div className="grid gap-5">
        <Loaded state={predictions}>
          {(data) => {
            const p = data.models[model]!
            const last = data.cycles.at(-1)!
            const rows = data.cycles.map((cycle, i) => ({
              cycle,
              ...Object.fromEntries(
                Object.entries(data.models).map(([k, v]) => [k, v.history[i]!]),
              ),
            }))
            const lines = shown.map((m) => ({
              key: m.id,
              label: m.label,
              color: MODEL_COLOR[m.id] ?? 'var(--series-1)',
            }))
            return (
              <div className="grid gap-5">
                <Figures
                  items={[
                    {
                      label: `Engine ${data.engine_id}, predicted RUL`,
                      value: `${fixed(p.current, 0)} cycles`,
                      detail: IS_STATIC ? 'Precomputed' : 'Computed by the API',
                    },
                    {
                      label: 'Likely range',
                      value: `${fixed(p.low, 0)}–${fixed(p.high, 0)}`,
                      detail: '10th to 90th percentile of validation errors',
                    },
                    { label: 'Prediction made at', value: `Cycle ${last}` },
                    {
                      label: 'Model',
                      value: modelLabel,
                      detail:
                        model === meta.selected_model
                          ? 'Selected by cross-validation'
                          : 'Not the selected model',
                    },
                  ]}
                />
                <ChartSection
                  title="Prediction history"
                  note="The estimate the model would have made at each cycle, using only data available by then."
                  table={{
                    head: ['Cycle', ...lines.map((l) => l.label)],
                    rows: rows.map((r) => [
                      r.cycle,
                      ...lines.map((l) => fixed((r as Record<string, number>)[l.key]!)),
                    ]),
                  }}
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    {lines.length > 1 ? <Legend items={lines} /> : <span />}
                    <label className="flex items-center gap-2 text-sm">
                      <input
                        type="checkbox"
                        className="size-4 accent-[var(--accent)]"
                        checked={compare}
                        onChange={(e) => setCompare(e.target.checked)}
                      />
                      Compare all trained models
                    </label>
                  </div>
                  <TimeSeries
                    label="Predicted RUL at each observed cycle"
                    data={rows}
                    x="cycle"
                    unit="Predicted RUL"
                    lines={lines}
                    fromZero
                    height={300}
                  />
                </ChartSection>
              </div>
            )
          }}
        </Loaded>

        <div className="grid items-start gap-5 xl:grid-cols-2">
          <Loaded state={explanation}>
            {(e) => {
              const rows = [
                ...e.contributions.map((c) => ({
                  name: featureName(c.source, c.statistic, meta.sensors),
                  value: c.contribution,
                  detail: `${meta.sensors.find((s) => s.id === c.source)?.description ?? c.source}, ${c.statistic}: ${Number(c.value.toPrecision(5))}`,
                })),
                { name: 'All other features', value: e.other_contribution },
              ]
              return (
                <ChartSection
                  title={`Why ${explained} predicts ${fixed(e.prediction, 0)} cycles`}
                  note={`This explains the ${explained} model${model === e.model ? '' : `, not ${modelLabel}`}. It starts from a baseline of ${fixed(e.baseline, 0)} cycles, its average output on training data. Each bar adds or removes cycles.`}
                  table={{
                    head: ['Feature', 'Contribution (cycles)'],
                    rows: [
                      ['Baseline', fixed(e.baseline)],
                      ...rows.map((r) => [r.name, signed(r.value)]),
                      ['Prediction', fixed(e.prediction)],
                    ],
                  }}
                >
                  <Legend
                    items={[
                      { label: 'Lowers predicted RUL', color: 'var(--pos)' },
                      { label: 'Raises predicted RUL', color: 'var(--neg)' },
                    ]}
                  />
                  <HBars
                    data={rows}
                    diverging
                    colors={['var(--pos)', 'var(--neg)']}
                    unit="SHAP contribution (cycles)"
                    format={(v) => signed(v)}
                    label="SHAP contributions to this prediction"
                  />
                </ChartSection>
              )
            }}
          </Loaded>
          <Loaded state={globals}>
            {(g) => {
              const rows = g.sources.slice(0, 11).map((s) => ({
                name: featureName(s.source, null, meta.sensors),
                value: s.importance,
                detail: meta.sensors.find((x) => x.id === s.source)?.description,
              }))
              return (
                <ChartSection
                  title={`What ${explained} relies on overall`}
                  note={`Mean absolute SHAP value over ${g.sample_rows.toLocaleString('en-US')} training cycles, with all features from one sensor combined.`}
                  table={{
                    head: ['Source', 'Mean |SHAP| (cycles)'],
                    rows: rows.map((r) => [r.name, fixed(r.value, 2)]),
                  }}
                >
                  <HBars
                    data={rows}
                    unit="Mean |SHAP| (cycles)"
                    format={(v) => fixed(v)}
                    label="Global feature importance"
                  />
                </ChartSection>
              )
            }}
          </Loaded>
        </div>

        <Section title="How to read these numbers">
          <ul className="grid max-w-[85ch] list-disc gap-2 pl-5">
            {cap && (
              <li>
                Training targets were capped at {cap} cycles, because early-life sensors carry
                little sign of wear. A prediction near {cap} means “no visible degradation yet”.
              </li>
            )}
            <li>
              The likely range comes from errors on held-out training engines with similar
              predictions. It is an empirical guide, not a guarantee.
            </li>
            <li>
              SHAP values describe how the model used its inputs. They do not identify the physical
              cause of a failure.
            </li>
            <li>
              FD001 simulates one operating condition and one fault mode. Real engines were not
              used.
            </li>
          </ul>
        </Section>
      </div>
    </>
  )
}
