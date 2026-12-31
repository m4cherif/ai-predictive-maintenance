import type { ReactNode } from 'react'
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  LabelList,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { niceTicks } from '../lib/stats'

export const AXIS = {
  tick: { fill: 'var(--muted)', fontSize: 12.5 },
  axisLine: { stroke: 'var(--axis)' },
  tickLine: false,
} as const

export const axisLabel = (value: string) =>
  ({ value, position: 'insideBottom', offset: -8, fill: 'var(--muted)', fontSize: 12.5 }) as const

const yLabel = (value: string) =>
  ({
    value,
    angle: -90,
    position: 'insideLeft',
    offset: 8,
    style: { textAnchor: 'middle' },
    fill: 'var(--muted)',
    fontSize: 12.5,
  }) as const

const refLabel = (value: string) =>
  ({ value, position: 'insideTopRight', fill: 'var(--ink)', fontSize: 12.5 }) as const

export function TooltipBox({ title, rows }: { title: string; rows: [string, ReactNode][] }) {
  return (
    <div className="panel px-3 py-2 text-[13px] shadow-md">
      <p className="font-semibold">{title}</p>
      <dl className="mt-1 grid grid-cols-[auto_auto] gap-x-4">
        {rows.map(([name, value]) => (
          <div key={name} className="contents">
            <dt className="text-muted">{name}</dt>
            <dd className="text-right tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

type Row = Record<string, unknown>
interface TipProps {
  active?: boolean
  payload?: readonly { payload?: unknown }[]
}

/** Adapter from Recharts tooltip props to TooltipBox. */
export function tip<T>(describe: (row: T) => { title: string; rows: [string, ReactNode][] }) {
  return ({ active, payload }: TipProps) => {
    const row = payload?.find((p) => p.payload)?.payload as T | undefined
    return active && row ? <TooltipBox {...describe(row)} /> : null
  }
}

export interface LineSpec {
  key: string
  label: string
  color: string
  width?: number
}

export function TimeSeries<T extends Row>({
  data,
  x,
  lines,
  band,
  reference,
  flags,
  unit,
  height = 280,
  fromZero = false,
  digits = 1,
  xLabel = 'Cycle',
  label,
}: {
  data: T[]
  x: string
  lines: LineSpec[]
  /** Key holding a [low, high] tuple drawn as a wash. */
  band?: { key: string; label: string; color: string }
  reference?: { y: number; label: string }
  /** Key that is a number on flagged rows and null elsewhere. */
  flags?: { key: string; label: string }
  unit: string
  height?: number
  fromZero?: boolean
  digits?: number
  xLabel?: string
  label: string
}) {
  const show = (v: unknown) => (typeof v === 'number' ? v.toFixed(digits) : '–')
  const values = data
    .flatMap((row) => [...lines.map((l) => row[l.key]), ...((band && (row[band.key] as number[])) || [])])
    .concat(reference ? [reference.y] : [])
    .filter((v): v is number => typeof v === 'number')
  const ticks = niceTicks(fromZero ? 0 : Math.min(...values), Math.max(...values))
  return (
    <div role="group" aria-label={label}>
      <ResponsiveContainer width="100%" height={height}>
        <ComposedChart data={data} margin={{ top: 12, right: 12, bottom: 18, left: 4 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis
            dataKey={x}
            type="number"
            domain={['dataMin', 'dataMax']}
            {...AXIS}
            label={axisLabel(xLabel)}
            tickCount={8}
          />
          <YAxis
            {...AXIS}
            axisLine={false}
            domain={[ticks[0]!, ticks.at(-1)!]}
            ticks={ticks}
            width={64}
            label={yLabel(unit)}
            tickFormatter={(v: number) => String(Number(v.toFixed(3)))}
          />
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: 'var(--axis)' }}
            content={tip<T>((row) => ({
              title: `${xLabel} ${row[x]}`,
              rows: [
                ...lines.map((l): [string, ReactNode] => [l.label, show(row[l.key])]),
                ...(band
                  ? [
                      [
                        band.label,
                        (row[band.key] as number[] | null)?.map(show).join(' to ') ?? '–',
                      ] as [string, ReactNode],
                    ]
                  : []),
                ...(reference
                  ? [[reference.label, show(reference.y)] as [string, ReactNode]]
                  : []),
              ],
            }))}
          />
          {band && (
            <Area
              dataKey={band.key}
              fill={band.color}
              fillOpacity={0.14}
              stroke="none"
              isAnimationActive={false}
              activeDot={false}
            />
          )}
          {reference && (
            <ReferenceLine
              y={reference.y}
              stroke="var(--muted)"
              strokeWidth={1.5}
              strokeDasharray="6 4"
              label={refLabel(`${reference.label} ${show(reference.y)}`)}
              ifOverflow="extendDomain"
            />
          )}
          {lines.map((l) => (
            <Line
              key={l.key}
              dataKey={l.key}
              stroke={l.color}
              strokeWidth={l.width ?? 2}
              dot={false}
              activeDot={{ r: 4 }}
              isAnimationActive={false}
            />
          ))}
          {flags && (
            <Line
              dataKey={flags.key}
              stroke="none"
              dot={{ r: 4, fill: 'var(--critical)', stroke: 'var(--surface)', strokeWidth: 1.5 }}
              activeDot={false}
              isAnimationActive={false}
            />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}

/** Vertical bars from a single baseline. */
export function Columns<T extends Row>({
  data,
  x,
  y,
  yName,
  xName,
  height = 240,
  color = 'var(--series-1)',
  format = String,
  labels = false,
  label,
}: {
  data: T[]
  x: string
  y: string
  yName: string
  xName: string
  height?: number
  color?: string
  format?: (v: number) => string
  labels?: boolean
  label: string
}) {
  const ticks = niceTicks(0, Math.max(...data.map((d) => d[y] as number)), 4)
  return (
    <div role="group" aria-label={label}>
      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={data} margin={{ top: 18, right: 8, bottom: 18, left: 4 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis dataKey={x} {...AXIS} label={axisLabel(xName)} />
          <YAxis
            {...AXIS}
            axisLine={false}
            width={56}
            domain={[0, ticks.at(-1)!]}
            ticks={ticks}
            label={yLabel(yName)}
            tickFormatter={format}
          />
          <Tooltip
            isAnimationActive={false}
            cursor={{ fill: 'var(--raised)' }}
            content={tip<T>((row) => ({
              title: `${xName}: ${row[x]}`,
              rows: [[yName, format(row[y] as number)]],
            }))}
          />
          <Bar
            dataKey={y}
            fill={color}
            radius={[4, 4, 0, 0]}
            maxBarSize={24}
            isAnimationActive={false}
          >
            {labels && (
              <LabelList
                dataKey={y}
                position="top"
                fill="var(--ink)"
                fontSize={12.5}
                formatter={(v: unknown) => format(v as number)}
              />
            )}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

/** Horizontal bars around zero (diverging) or from zero (single hue). */
export function HBars({
  data,
  unit,
  diverging = false,
  colors = ['var(--neg)', 'var(--pos)'],
  format,
  label,
  labelWidth = 128,
}: {
  data: { name: string; value: number; detail?: string }[]
  unit: string
  diverging?: boolean
  /** Fill for negative and positive bars when diverging. */
  colors?: [string, string]
  format: (v: number) => string
  label: string
  labelWidth?: number
}) {
  // Leave room for the value label beyond the longest bar.
  const extent = Math.max(...data.map((d) => Math.abs(d.value)), 1e-9) * (diverging ? 1.45 : 1.2)
  const ticks = niceTicks(diverging ? -extent : 0, extent, 4)
  return (
    <div role="group" aria-label={label}>
      <ResponsiveContainer width="100%" height={data.length * 30 + 44}>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 14, bottom: 18, left: 0 }}>
          <CartesianGrid stroke="var(--line)" horizontal={false} />
          <XAxis
            type="number"
            {...AXIS}
            domain={[ticks[0]!, ticks.at(-1)!]}
            ticks={ticks}
            label={axisLabel(unit)}
          />
          <YAxis
            type="category"
            dataKey="name"
            {...AXIS}
            axisLine={false}
            width={labelWidth}
            interval={0}
          />
          <Tooltip
            isAnimationActive={false}
            cursor={{ fill: 'var(--raised)' }}
            content={tip<(typeof data)[number]>((row) => ({
              title: row.detail ?? row.name,
              rows: [[unit, format(row.value)]],
            }))}
          />
          {diverging && <ReferenceLine x={0} stroke="var(--axis)" />}
          <Bar dataKey="value" maxBarSize={16} radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {data.map((d) => (
              <Cell
                key={d.name}
                fill={diverging ? colors[d.value < 0 ? 0 : 1] : 'var(--series-1)'}
              />
            ))}
            <LabelList
              dataKey="value"
              position="right"
              fill="var(--ink)"
              fontSize={12.5}
              formatter={(v: unknown) => format(v as number)}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export function ActualVsPredicted({
  points,
  label,
}: {
  points: { engine: number; actual: number; predicted: number }[]
  label: string
}) {
  const top = Math.ceil(Math.max(...points.flatMap((p) => [p.actual, p.predicted])) / 25) * 25
  const ticks = Array.from({ length: top / 25 + 1 }, (_, i) => i * 25)
  return (
    <div role="group" aria-label={label}>
      <ResponsiveContainer width="100%" height={340}>
        <ScatterChart margin={{ top: 12, right: 12, bottom: 18, left: 4 }}>
          <CartesianGrid stroke="var(--line)" />
          <XAxis
            type="number"
            dataKey="actual"
            domain={[0, top]}
            ticks={ticks}
            {...AXIS}
            label={axisLabel('Actual RUL (cycles)')}
          />
          <YAxis
            type="number"
            dataKey="predicted"
            domain={[0, top]}
            ticks={ticks}
            {...AXIS}
            width={56}
            label={yLabel('Predicted RUL')}
          />
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: top, y: top },
            ]}
            stroke="var(--muted)"
            strokeWidth={1.5}
            strokeDasharray="6 4"
          />
          <Tooltip
            isAnimationActive={false}
            cursor={false}
            content={tip<(typeof points)[number]>((p) => ({
              title: `Engine ${p.engine}`,
              rows: [
                ['Actual', p.actual.toFixed(0)],
                ['Predicted', p.predicted.toFixed(1)],
                ['Error', (p.predicted - p.actual).toFixed(1)],
              ],
            }))}
          />
          <Scatter
            data={points}
            fill="var(--series-1)"
            stroke="var(--surface)"
            strokeWidth={1.5}
            isAnimationActive={false}
          />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  )
}
