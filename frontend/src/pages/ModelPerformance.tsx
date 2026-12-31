import { useState } from 'react'
import { ActualVsPredicted, Columns, TimeSeries } from '../components/charts'
import {
  ChartSection,
  Field,
  Legend,
  Loaded,
  Notice,
  PageHeader,
  Section,
  TableScroll,
} from '../components/ui'
import { api } from '../lib/api'
import { bytes, fixed, integer, percent, signed } from '../lib/format'
import { useAsync } from '../lib/hooks'
import { histogram, mean, rmse } from '../lib/stats'
import type { ModelResult, Performance } from '../lib/types'

const RUL_BANDS: [number, number][] = [
  [0, 25],
  [26, 50],
  [51, 75],
  [76, 100],
  [101, 1000],
]

function Benchmark({ perf }: { perf: Performance }) {
  const primary = perf.models.filter((m) => m.primary)
  return (
    <Section
      title="Model comparison"
      note={`Validation: ${perf.cv.endpoints} endpoints from ${perf.cv.folds}-fold cross-validation grouped by engine. Test: last observed cycle of ${perf.actual.length} official test engines against uncapped RUL.`}
    >
      <TableScroll label="Model comparison">
        <table className="data-table">
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Validation RMSE</th>
              <th className="num">Test RMSE (95% CI)</th>
              <th className="num">Test MAE</th>
              <th className="num">Test R²</th>
              <th className="num">NASA score</th>
              <th className="num">Training</th>
              <th className="num">Latency</th>
              <th className="num">Size</th>
            </tr>
          </thead>
          <tbody>
            {primary.map((m) => (
              <tr key={m.id} className={m.id === perf.selected ? 'bg-accent-soft' : ''}>
                <td className="whitespace-nowrap font-medium">
                  {m.label}
                  {m.id === perf.selected && (
                    <span className="block text-[13px] font-normal text-muted">
                      Selected on validation
                    </span>
                  )}
                </td>
                <td className="num">{fixed(m.cv.rmse, 2)}</td>
                <td className="num whitespace-nowrap">
                  <span className="font-semibold">{fixed(m.test.rmse, 2)}</span>{' '}
                  <span className="text-muted">
                    ({fixed(m.test_bootstrap.rmse_low)}–{fixed(m.test_bootstrap.rmse_high)})
                  </span>
                </td>
                <td className="num">{fixed(m.test.mae, 2)}</td>
                <td className="num">{fixed(m.test.r2, 3)}</td>
                <td className="num">{integer(m.test.nasa_score)}</td>
                <td className="num whitespace-nowrap">{fixed(m.training.seconds)} s</td>
                <td className="num whitespace-nowrap">{fixed(m.latency_ms.median)} ms</td>
                <td className="num whitespace-nowrap">{bytes(m.size_bytes)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
      <p className="mt-3 max-w-[90ch] text-sm text-muted">
        Lower is better except for R². The NASA score sums an exponential penalty that is harsher
        for late predictions. Latency covers feature preparation and prediction for one engine with{' '}
        {primary[0]?.latency_ms.history_cycles} observed cycles, on a laptop CPU.
      </p>
    </Section>
  )
}

function Ablation({ perf }: { perf: Performance }) {
  const pairs = perf.models
    .filter((m) => m.primary)
    .map((m) => [m, perf.models.find((o) => o.id === `${m.id}_uncapped`)] as const)
    .filter((p): p is readonly [ModelResult, ModelResult] => Boolean(p[1]))
  if (!pairs.length) return null
  return (
    <Section
      title="Effect of capping the training target"
      note={`Primary models learn RUL capped at ${pairs[0]![0].rul_cap} cycles. The same models were also trained on uncapped RUL. All scores use uncapped truth. Uncapped training can score better across whole lifetimes, but it is much less accurate near failure, where planning decisions are made.`}
    >
      <TableScroll label="Capped and uncapped comparison">
        <table className="data-table">
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Val. RMSE, capped</th>
              <th className="num">Val. RMSE, uncapped</th>
              <th className="num">Test RMSE, capped</th>
              <th className="num">Test RMSE, uncapped</th>
              <th className="num">NASA, capped</th>
              <th className="num">NASA, uncapped</th>
            </tr>
          </thead>
          <tbody>
            {pairs.map(([a, b]) => (
              <tr key={a.id}>
                <td className="whitespace-nowrap font-medium">{a.label}</td>
                <td className="num">{fixed(a.cv.rmse, 2)}</td>
                <td className="num">{fixed(b.cv.rmse, 2)}</td>
                <td className="num">{fixed(a.test.rmse, 2)}</td>
                <td className="num">{fixed(b.test.rmse, 2)}</td>
                <td className="num">{integer(a.test.nasa_score)}</td>
                <td className="num">{integer(b.test.nasa_score)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
    </Section>
  )
}

function ErrorAnalysis({ perf, model }: { perf: Performance; model: ModelResult }) {
  const predicted = perf.predicted[model.id]!
  const points = perf.engine_ids.map((engine, i) => ({
    engine,
    actual: perf.actual[i]!,
    predicted: predicted[i]!,
    observed: perf.observed_cycles[i]!,
    error: predicted[i]! - perf.actual[i]!,
  }))
  const bins = histogram(
    points.map((p) => p.error),
    10,
  ).map((b) => ({ range: String(b.from).replace('-', '−'), engines: b.count }))
  const bands = RUL_BANDS.map(([lo, hi]) => {
    const errors = points.filter((p) => p.actual >= lo && p.actual <= hi).map((p) => p.error)
    return {
      range: hi === 1000 ? `${lo}+` : `${lo}–${hi}`,
      n: errors.length,
      rmse: errors.length ? rmse(errors) : 0,
      bias: errors.length ? mean(errors) : 0,
    }
  }).filter((b) => b.n)
  const worst = [...points].sort((a, b) => Math.abs(b.error) - Math.abs(a.error)).slice(0, 8)
  return (
    <div className="grid gap-5">
      <div className="grid items-start gap-5 xl:grid-cols-2">
        <ChartSection
          title="Predicted and actual RUL"
          note="One dot per test engine. Dots above the dashed line are late predictions."
          table={{
            head: ['Engine', 'Actual', 'Predicted', 'Error'],
            rows: points.map((p) => [
              p.engine,
              p.actual,
              fixed(p.predicted),
              signed(p.error),
            ]),
          }}
        >
          <ActualVsPredicted points={points} label="Predicted against actual RUL" />
        </ChartSection>
        <ChartSection
          title="Residual distribution"
          note={`Predicted minus actual, in cycles. Average ${signed(model.test.bias)}. ${percent(model.test.late_share)} of engines are predicted late.`}
          table={{
            head: ['Residual from (10-cycle bins)', 'Engines'],
            rows: bins.map((b) => [b.range, b.engines]),
          }}
        >
          <Columns
            data={bins}
            x="range"
            y="engines"
            xName="Residual, lower edge of 10-cycle bin"
            yName="Engines"
            height={340}
            label="Residual histogram"
          />
        </ChartSection>
      </div>
      <div className="grid items-start gap-5 xl:grid-cols-2">
        <ChartSection
          title="Error by actual RUL"
          note="Accuracy matters most close to failure."
          table={{
            head: ['Actual RUL', 'Engines', 'RMSE', 'Average error'],
            rows: bands.map((b) => [b.range, b.n, fixed(b.rmse), signed(b.bias)]),
          }}
        >
          <Columns
            data={bands}
            x="range"
            y="rmse"
            xName="Actual RUL (cycles)"
            yName="RMSE"
            format={(v) => fixed(v)}
            labels
            height={290}
            label="RMSE by actual RUL"
          />
        </ChartSection>
        <Section title="Largest errors">
          <TableScroll label="Largest errors">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Engine</th>
                  <th className="num">Observed</th>
                  <th className="num">Actual</th>
                  <th className="num">Predicted</th>
                  <th className="num">Error</th>
                </tr>
              </thead>
              <tbody>
                {worst.map((p) => (
                  <tr key={p.engine}>
                    <td>Engine {p.engine}</td>
                    <td className="num">{p.observed}</td>
                    <td className="num">{p.actual}</td>
                    <td className="num">{fixed(p.predicted)}</td>
                    <td className="num font-medium">{signed(p.error)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TableScroll>
        </Section>
      </div>
    </div>
  )
}

export function ModelPerformance() {
  const state = useAsync(api.performance, 'performance')
  const [chosen, setChosen] = useState<string | null>(null)
  return (
    <>
      <PageHeader title="Model performance">
        Benchmark results on engines the models never saw during training.
      </PageHeader>
      <Loaded state={state}>
        {(perf) => {
          const model = perf.models.find((m) => m.id === (chosen ?? perf.selected))!
          const selected = perf.models.find((m) => m.id === perf.selected)!
          return (
            <div className="grid gap-5">
              <Notice title="Retrospective view.">
                This page compares predictions with the true RUL published by NASA. The operational
                pages never use that information.
              </Notice>
              <Benchmark perf={perf} />
              <Section title="How certain is the ranking?">
                <TableScroll label="Ranking certainty">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th className="num">Fold RMSE range</th>
                        <th className="num">Test RMSE minus {selected.label} (95% CI)</th>
                        <th className="num">Late predictions</th>
                        <th className="num">Likely-range coverage</th>
                      </tr>
                    </thead>
                    <tbody>
                      {perf.models
                        .filter((m) => m.primary)
                        .map((m) => (
                          <tr key={m.id}>
                            <td className="whitespace-nowrap font-medium">{m.label}</td>
                            <td className="num">
                              {fixed(Math.min(...m.cv_fold_rmse))}–
                              {fixed(Math.max(...m.cv_fold_rmse))}
                            </td>
                            <td className="num">
                              {m.id === perf.selected
                                ? 'Reference'
                                : `${signed(m.test_bootstrap.diff_low)} to ${signed(m.test_bootstrap.diff_high)}`}
                            </td>
                            <td className="num">{percent(m.test.late_share)}</td>
                            <td className="num">{percent(m.band_coverage)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </TableScroll>
                <p className="mt-3 max-w-[90ch] text-sm text-muted">
                  Intervals come from 5,000 paired bootstrap resamples of the test engines. If an
                  interval includes zero, this test set cannot separate the two models. The likely
                  range is designed to cover 80% of engines.
                </p>
              </Section>
              <div className="flex flex-wrap items-end justify-between gap-4 pt-3">
                <h2 className="text-xl font-semibold tracking-tight">Error analysis</h2>
                <Field label="Model">
                  <select
                    className="control"
                    value={model.id}
                    onChange={(e) => setChosen(e.target.value)}
                  >
                    {perf.models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </Field>
              </div>
              <ErrorAnalysis perf={perf} model={model} />
              <Ablation perf={perf} />
              {perf.lstm_loss.length > 0 && (
                <ChartSection
                  title="LSTM training"
                  note="Error against the training target after each epoch. Training stopped when held-out engines no longer improved, and the best epoch was kept."
                  table={{
                    head: ['Epoch', 'Training RMSE', 'Held-out RMSE'],
                    rows: perf.lstm_loss.map((l) => [
                      l.epoch,
                      fixed(l.train_rmse, 2),
                      fixed(l.validation_rmse, 2),
                    ]),
                  }}
                >
                  <Legend
                    items={[
                      { label: 'Training', color: 'var(--series-1)' },
                      { label: 'Held-out engines', color: 'var(--series-2)' },
                    ]}
                  />
                  <TimeSeries
                    label="LSTM loss by epoch"
                    data={perf.lstm_loss.map((l) => ({ ...l }))}
                    x="epoch"
                    xLabel="Epoch"
                    unit="RMSE (cycles)"
                    digits={2}
                    lines={[
                      { key: 'train_rmse', label: 'Training', color: 'var(--series-1)' },
                      { key: 'validation_rmse', label: 'Held-out', color: 'var(--series-2)' },
                    ]}
                  />
                </ChartSection>
              )}
            </div>
          )
        }}
      </Loaded>
    </>
  )
}
