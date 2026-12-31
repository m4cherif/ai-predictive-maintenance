import type { ReactNode } from 'react'
import { Columns } from '../components/charts'
import { ChartSection, External, Loaded, PageHeader, Section, TableScroll } from '../components/ui'
import { api } from '../lib/api'
import { fixed, integer, signed } from '../lib/format'
import { useAsync } from '../lib/hooks'
import type { DatasetInfo } from '../lib/types'

function Doc({ title, children }: { title: string; children: ReactNode }) {
  return (
    <Section title={title}>
      <div className="prose-doc -mt-3">{children}</div>
    </Section>
  )
}

function Source({ d }: { d: DatasetInfo }) {
  const p = d.provenance
  return (
    <Doc title="Dataset source">
      {p.source === 'nasa' ? (
        <>
          <p>
            C-MAPSS Turbofan Engine Degradation Simulation, subset FD001, downloaded from NASA’s
            open data portal: <External href={p.landing_page!}>{p.landing_page}</External>
          </p>
          <p>
            Retrieved {p.retrieved_utc?.slice(0, 10)}. Every file is checked against a recorded
            SHA-256 before use. {p.license_note} Raw files are therefore not redistributed with the
            code.
          </p>
          <dl className="mt-3 grid gap-2">
            {Object.entries(p.file_sha256 ?? {}).map(([name, hash]) => (
              <div key={name}>
                <dt className="text-sm text-muted">{name}</dt>
                <dd>
                  <code>{hash}</code>
                </dd>
              </div>
            ))}
          </dl>
        </>
      ) : (
        <p>{p.license_note}</p>
      )}
    </Doc>
  )
}

function Characteristics({ d }: { d: DatasetInfo }) {
  const name = (s: string) => d.sensors.find((x) => x.id === s)?.symbol ?? s
  const bins = d.eda.lifetime_histogram.map((b) => ({
    range: `${Math.round(b.from)}–${Math.round(b.to)}`,
    engines: b.engines,
  }))
  return (
    <div className="grid items-start gap-5 xl:grid-cols-2">
      <Section title="Dataset characteristics">
        <TableScroll label="Dataset characteristics">
          <table className="data-table">
            <thead>
              <tr>
                <th>Property</th>
                <th className="num">Training</th>
                <th className="num">Test</th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ['Engines', d.train.engines, d.test.engines],
                  ['Rows (engine cycles)', d.train.rows, d.test.rows],
                  ['Shortest history', d.train.cycles_min, d.test.cycles_min],
                  ['Median history', d.train.cycles_median, d.test.cycles_median],
                  ['Longest history', d.train.cycles_max, d.test.cycles_max],
                ] as const
              ).map(([label, a, b]) => (
                <tr key={label}>
                  <td>{label}</td>
                  <td className="num">{integer(a)}</td>
                  <td className="num">{integer(b)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
        <p className="mt-3 text-sm">
          Each row holds an engine number, a cycle, 3 operating settings and 21 sensors. Validation
          found no missing values, duplicate cycles or gaps.
        </p>
        <p className="mt-2 text-sm">
          Constant columns: {d.constant.map(name).join(', ')}. Near-constant:{' '}
          {d.near_constant.map(name).join(', ') || 'none'}. The models do not use them.
        </p>
      </Section>
      <ChartSection
        title="Lifetimes of training engines"
        table={{
          head: ['Cycles to failure', 'Engines'],
          rows: bins.map((b) => [b.range, b.engines]),
        }}
      >
        <Columns
          data={bins}
          x="range"
          y="engines"
          xName="Cycles to failure"
          yName="Engines"
          height={280}
          label="Histogram of training engine lifetimes"
        />
      </ChartSection>
    </div>
  )
}

function Sensors({ d }: { d: DatasetInfo }) {
  return (
    <Section
      title="Sensors"
      note="Ranges come from training engines. Correlation is Spearman’s rank correlation with remaining life."
    >
      <TableScroll label="Sensors" maxHeight={460}>
        <table className="data-table">
          <thead>
            <tr>
              <th>Sensor</th>
              <th>Measurement</th>
              <th>Unit</th>
              <th className="num">Minimum</th>
              <th className="num">Maximum</th>
              <th className="num">Correlation with RUL</th>
            </tr>
          </thead>
          <tbody>
            {d.sensors.map((s) => {
              const r = d.sensor_ranges[s.id]!
              const corr = d.eda.spearman_with_rul[s.id]
              return (
                <tr key={s.id}>
                  <td className="whitespace-nowrap font-medium">
                    {s.symbol} <span className="font-normal text-muted">{s.id}</span>
                  </td>
                  <td>{s.description}</td>
                  <td>{s.unit}</td>
                  <td className="num">{fixed(r.min, 2)}</td>
                  <td className="num">{fixed(r.max, 2)}</td>
                  <td className="num">{corr === undefined ? 'Not used' : signed(corr, 2)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </TableScroll>
    </Section>
  )
}

export function Methodology() {
  const state = useAsync(api.dataset, 'dataset')
  return (
    <>
      <PageHeader title="Data & methodology">
        Where the data comes from, how the models are built, and what the results can support.
      </PageHeader>
      <Loaded state={state}>
        {(d) => {
          const { target, split, features, models, seed } = d.config
          return (
            <div className="grid gap-5">
              <Source d={d} />
              <Characteristics d={d} />
              <Sensors d={d} />
              <Doc title="Simulation assumptions">
                <ul>
                  <li>Data comes from the C-MAPSS simulator, not from engines in service.</li>
                  <li>FD001 covers one operating condition (sea level) and one fault mode (HPC degradation).</li>
                  <li>Each engine starts with unknown wear, and its sensors include noise.</li>
                  <li>Training engines run to failure. Test histories stop some time earlier.</li>
                </ul>
              </Doc>
              <Doc title="Preprocessing and features">
                <p>
                  RUL for a training engine is its last cycle minus the current cycle.
                  {target.rul_cap
                    ? ` For training only, the target is capped at ${target.rul_cap} cycles, because sensors show little wear early in life. Evaluation always uses uncapped values.`
                    : ''}
                </p>
                <p>
                  The tabular models use {d.eda.n_tabular_features} features: the cycle number, the{' '}
                  {d.eda.selected_settings.length} varying settings, {d.eda.selected_sensors.length}{' '}
                  informative sensors, and for each sensor:
                </p>
                <ul>
                  <li>mean, standard deviation, minimum and maximum over the last {features.window} cycles</li>
                  <li>change since the previous cycle</li>
                  <li>linear trend over the last {features.window} cycles</li>
                  <li>drift from the engine’s own first {features.baseline_cycles} cycles</li>
                </ul>
                <p>
                  The LSTM reads the last {models.lstm.sequence_length} cycles directly. Shorter
                  histories are padded by repeating the first reading.
                </p>
              </Doc>
              <Doc title="Models">
                <ul>
                  <li>Median baseline: always predicts the median training RUL.</li>
                  <li>Ridge regression: standardised features, penalty {models.ridge.alpha}.</li>
                  <li>
                    Random forest: {models.random_forest.n_estimators} trees, depth up to{' '}
                    {models.random_forest.max_depth ?? 'unlimited'}, at least{' '}
                    {models.random_forest.min_samples_leaf} rows per leaf.
                  </li>
                  <li>
                    XGBoost: up to {models.xgboost.n_estimators} trees of depth{' '}
                    {models.xgboost.max_depth}, learning rate {models.xgboost.learning_rate}, early
                    stopping.
                  </li>
                  <li>
                    LSTM: one layer of {models.lstm.hidden_size} units, up to{' '}
                    {models.lstm.max_epochs} epochs, early stopping after {models.lstm.patience}{' '}
                    without improvement.
                  </li>
                  <li>Isolation Forest: unsupervised, fitted on early-life cycles only.</li>
                </ul>
                <p>Settings were fixed in advance. No hyperparameter search was run.</p>
              </Doc>
              <Doc title="Evaluation">
                <ol>
                  <li>
                    {split.cv_folds}-fold cross-validation on training engines. Each engine is held
                    out once and scored at up to {split.endpoints_per_engine} random cut-off cycles
                    after cycle {split.min_observed_cycles}.
                  </li>
                  <li>The model with the lowest cross-validation RMSE is selected and recorded.</li>
                  <li>Every model is refitted on the training engines.</li>
                  <li>The official test set is scored only after selection, at each engine’s last observed cycle.</li>
                </ol>
                <p>
                  The NASA score adds exp(−d/13) − 1 for early and exp(d/10) − 1 for late
                  predictions, where d is predicted minus actual RUL.
                </p>
              </Doc>
              <Doc title="Leakage prevention">
                <ul>
                  <li>Engines, never individual rows, are assigned to folds.</li>
                  <li>Column selection and scaling are learned inside each fold’s fitting engines.</li>
                  <li>Early stopping uses separate engines, not the fold being scored.</li>
                  <li>All features look backwards. Tests confirm that changing future rows leaves past features unchanged.</li>
                  <li>Engine numbers are never a feature.</li>
                  <li>The code refuses to score the test set before model selection is saved.</li>
                </ul>
              </Doc>
              <Doc title="Limitations">
                <ul>
                  <li>Results hold for simulated FD001 data and may not transfer to other conditions, faults or real engines.</li>
                  <li>With 100 test engines, small differences between models are not conclusive.</li>
                  <li>Capped targets cannot distinguish long remaining lives from one another.</li>
                  <li>Anomaly scores have no labels to check against.</li>
                  <li>Maintenance thresholds, capacity and hours are illustrative.</li>
                </ul>
              </Doc>
              <Doc title="Reproduce these results">
                <p>From the repository root, after installing the package:</p>
                <pre className="mt-3 overflow-x-auto rounded-md border border-line bg-raised p-4 font-mono text-[13px]">
                  {[
                    'python -m turbofan_pdm prepare',
                    'python -m turbofan_pdm all',
                    'python -m turbofan_pdm serve',
                  ].join('\n')}
                </pre>
                <p>
                  Random seed {seed}. Trained with{' '}
                  {Object.entries(d.environment)
                    .map(([k, v]) => `${k} ${v}`)
                    .join(', ')}
                  .
                </p>
              </Doc>
              <Doc title="References">
                <ul>
                  <li>
                    A. Saxena, K. Goebel, D. Simon and N. Eklund, “Damage Propagation Modeling for
                    Aircraft Engine Run-to-Failure Simulation”, PHM08, Denver, 2008.
                  </li>
                  <li>
                    F. O. Heimes, “Recurrent Neural Networks for Remaining Useful Life Estimation”,
                    PHM08, 2008.
                  </li>
                  <li>
                    S. M. Lundberg et al., “From local explanations to global understanding with
                    explainable AI for trees”, Nature Machine Intelligence 2, 2020.
                  </li>
                  <li>F. T. Liu, K. M. Ting and Z.-H. Zhou, “Isolation Forest”, ICDM, 2008.</li>
                </ul>
              </Doc>
            </div>
          )
        }}
      </Loaded>
    </>
  )
}
