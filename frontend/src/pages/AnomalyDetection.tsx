import { useState } from 'react'
import { Columns, HBars, TimeSeries } from '../components/charts'
import {
  ChartSection,
  EngineSelect,
  Field,
  Figures,
  Legend,
  Loaded,
  Notice,
  PageHeader,
  Section,
  TableScroll,
} from '../components/ui'
import { api } from '../lib/api'
import { fixed, integer, percent, signed } from '../lib/format'
import { useAsync, useMeta, useSelection } from '../lib/hooks'
import { trailingFlags } from '../lib/stats'

export function AnomalyDetection() {
  const meta = useMeta()
  const { engine, setEngine } = useSelection()
  const [quantile, setQuantile] = useState(meta.anomaly.default_quantile)
  const ranking = useAsync(api.anomalyRanking, 'ranking')
  const history = useAsync(() => api.anomalies(engine), String(engine))
  const threshold = meta.anomaly.thresholds[quantile]!
  const info = meta.anomaly
  const sensor = (id: string) => meta.sensors.find((s) => s.id === id)!
  const ids = ranking.data?.engines.map((e) => e.engine_id).sort((a, b) => a - b) ?? []

  return (
    <>
      <PageHeader
        title="Anomaly detection"
        actions={
          <>
            <EngineSelect ids={ids} />
            <Field label="Flag threshold">
              <select
                className="control"
                value={quantile}
                onChange={(e) => setQuantile(e.target.value)}
              >
                {Object.entries(info.thresholds).map(([q, t]) => (
                  <option key={q} value={q}>
                    {fixed(Number(q) * 100, 1)}th percentile ({fixed(t, 3)})
                  </option>
                ))}
              </select>
            </Field>
          </>
        }
      >
        How far each engine’s sensors have moved from normal early-life behaviour.
      </PageHeader>
      <div className="grid gap-5">
        <Notice>
          Scores show statistical deviation, not confirmed mechanical faults. The dataset has no
          anomaly labels, so detection accuracy cannot be measured.
        </Notice>
        <Loaded state={history}>
          {(data) => {
            const flags = data.scores.map((s) => s > threshold)
            const recent = trailingFlags(flags, info.persistence_window)
            const rows = data.cycles.map((cycle, i) => ({
              cycle,
              score: data.scores[i]!,
              flagged: flags[i] ? data.scores[i]! : null,
            }))
            const deviationAt = (i: number) =>
              Object.entries(data.deviations)
                .map(([id, z]) => ({ id, z: z[i]! }))
                .sort((a, b) => Math.abs(b.z) - Math.abs(a.z))
            const latest = deviationAt(data.cycles.length - 1).map((d) => ({
              name: sensor(d.id).symbol,
              value: d.z,
              detail: sensor(d.id).description,
            }))
            const flaggedRows = rows
              .map((r, i) => ({ ...r, i }))
              .filter((r) => r.flagged !== null)
              .reverse()
            const persistentFrom = rows.findIndex(
              (_, i) =>
                trailingFlags(flags.slice(0, i + 1), info.persistence_window) >=
                info.persistence_min,
            )
            return (
              <div className="grid gap-5">
                <Figures
                  items={[
                    {
                      label: `Engine ${data.engine_id}, latest score`,
                      value: fixed(data.scores.at(-1)!, 3),
                      detail: `Threshold ${fixed(threshold, 3)}`,
                    },
                    {
                      label: 'Flagged cycles',
                      value: `${flaggedRows.length} of ${rows.length}`,
                    },
                    {
                      label: 'First persistent',
                      value: persistentFrom < 0 ? 'Never' : `Cycle ${rows[persistentFrom]!.cycle}`,
                      detail: 'Isolated flags are often noise',
                    },
                    {
                      label: 'Persistent anomaly',
                      value: recent >= info.persistence_min ? 'Yes' : 'No',
                      detail: `${recent} of the last ${info.persistence_window} cycles flagged`,
                    },
                  ]}
                />
                <ChartSection
                  title="Anomaly score history"
                  note="Isolation Forest score at each cycle. Higher means more unusual."
                  table={{
                    head: ['Cycle', 'Score', 'Flagged'],
                    rows: rows.map((r) => [
                      r.cycle,
                      fixed(r.score, 4),
                      r.flagged === null ? 'No' : 'Yes',
                    ]),
                  }}
                >
                  <Legend
                    items={[
                      { label: 'Score', color: 'var(--series-1)' },
                      { label: 'Flagged cycle', color: 'var(--critical)' },
                      { label: 'Threshold', color: 'var(--muted)', dashed: true },
                    ]}
                  />
                  <TimeSeries
                    label="Anomaly score at each cycle with threshold"
                    data={rows}
                    x="cycle"
                    unit="Anomaly score"
                    digits={3}
                    lines={[{ key: 'score', label: 'Score', color: 'var(--series-1)' }]}
                    reference={{ y: threshold, label: 'Threshold' }}
                    flags={{ key: 'flagged', label: 'Flagged' }}
                  />
                </ChartSection>
                <div className="grid items-start gap-5 xl:grid-cols-2">
                  <ChartSection
                    title="Sensor deviations at the latest cycle"
                    note={`Average of the last ${info.smoothing_window} readings, in standard deviations from the early-life reference.`}
                    table={{
                      head: ['Sensor', 'Deviation (SD)'],
                      rows: latest.map((d) => [d.name, signed(d.value, 2)]),
                    }}
                  >
                    <Legend
                      items={[
                        { label: 'Below reference', color: 'var(--neg)' },
                        { label: 'Above reference', color: 'var(--pos)' },
                      ]}
                    />
                    <HBars
                      data={latest}
                      diverging
                      unit="Deviation (SD)"
                      format={(v) => signed(v)}
                      label="Latest sensor deviations"
                      labelWidth={72}
                    />
                  </ChartSection>
                  <Section title="Flagged observations" note="Most recent first.">
                    {flaggedRows.length ? (
                      <TableScroll label="Flagged observations" maxHeight={430}>
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Cycle</th>
                              <th className="num">Score</th>
                              <th>Largest deviations</th>
                            </tr>
                          </thead>
                          <tbody>
                            {flaggedRows.map((r) => (
                              <tr key={r.cycle}>
                                <td>{r.cycle}</td>
                                <td className="num">{fixed(r.score, 3)}</td>
                                <td>
                                  {deviationAt(r.i)
                                    .slice(0, 3)
                                    .map((d) => `${sensor(d.id).symbol} ${signed(d.z)}`)
                                    .join(', ')}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </TableScroll>
                    ) : (
                      <p className="text-muted">No cycle of this engine exceeds the threshold.</p>
                    )}
                  </Section>
                </div>
              </div>
            )
          }}
        </Loaded>
        <Loaded state={ranking}>
          {(data) => {
            const persistentCount = data.engines.filter(
              (e) => e.by_quantile[quantile]!.persistent,
            ).length
            const stages = [...data.life_stages].reverse().map((s) => ({
              range: s.rul_to === null ? `${s.rul_from}+` : `${s.rul_from}–${s.rul_to}`,
              share: s.flagged_share,
              cycles: s.cycles,
            }))
            return (
              <div className="grid items-start gap-5 xl:grid-cols-2">
                <Section
                  title="Fleet ranking"
                  note={`${persistentCount} engines show a persistent anomaly at this threshold. Select a row to view it above.`}
                >
                  <TableScroll label="Fleet anomaly ranking" maxHeight={430}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Engine</th>
                          <th className="num">Latest score</th>
                          <th className="num">Flagged</th>
                          <th>Persistent</th>
                          <th>Top sensor</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.engines.map((e) => (
                          <tr
                            key={e.engine_id}
                            className={e.engine_id === engine ? 'bg-accent-soft' : ''}
                          >
                            <td>
                              <button
                                type="button"
                                className="whitespace-nowrap font-medium text-accent hover:underline"
                                aria-current={e.engine_id === engine || undefined}
                                onClick={() => {
                                  setEngine(e.engine_id)
                                  window.scrollTo({ top: 0 })
                                }}
                              >
                                Engine {e.engine_id}
                              </button>
                            </td>
                            <td className="num">{fixed(e.latest_score, 3)}</td>
                            <td className="num whitespace-nowrap">
                              {e.by_quantile[quantile]!.flagged} of {e.observed_cycles}
                            </td>
                            <td>{e.by_quantile[quantile]!.persistent ? 'Yes' : 'No'}</td>
                            <td className="whitespace-nowrap">
                              {sensor(e.top_sensor).symbol} {signed(e.top_deviation)} SD
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </TableScroll>
                </Section>
                <ChartSection
                  title="Flag rate by remaining life in training engines"
                  note={`Share of cycles above the ${fixed(Number(data.default_quantile) * 100, 1)}th percentile threshold. Flags become common as failure approaches. This is descriptive, not an accuracy figure.`}
                  table={{
                    head: ['Cycles before failure', 'Flagged', 'Cycles'],
                    rows: stages.map((s) => [s.range, percent(s.share, 1), integer(s.cycles)]),
                  }}
                >
                  <Columns
                    data={stages}
                    x="range"
                    y="share"
                    xName="Cycles before failure"
                    yName="Flagged"
                    format={(v) => percent(v)}
                    labels
                    height={300}
                    label="Flag rate by remaining life"
                  />
                </ChartSection>
              </div>
            )
          }}
        </Loaded>
        <Section title="Reference population">
          <p className="max-w-[85ch]">
            The Isolation Forest was fitted on the first {info.reference_cycles} cycles of{' '}
            {info.fit_engines} training engines. Thresholds are percentiles of its scores on the
            same early cycles of {info.calibration_engines} other training engines. At the 99th
            percentile, about 1 in 100 healthy-reference cycles would be flagged by chance.
          </p>
        </Section>
      </div>
    </>
  )
}
