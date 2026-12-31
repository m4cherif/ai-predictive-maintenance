import {
  AlertTriangle,
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  CircleCheck,
  Info,
  LoaderCircle,
  OctagonAlert,
  RotateCw,
  Table2,
  TriangleAlert,
  Wrench,
} from 'lucide-react'
import { type ReactNode, useId, useState } from 'react'
import type { Async } from '../lib/hooks'
import { useMeta, useSelection } from '../lib/hooks'
import type { Band } from '../lib/types'

export function PageHeader({
  title,
  children,
  actions,
}: {
  title: string
  children?: ReactNode
  actions?: ReactNode
}) {
  return (
    <header className="mb-6 flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
      <div className="max-w-[70ch]">
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        {children && <p className="mt-1 text-muted">{children}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-end gap-3">{actions}</div>}
    </header>
  )
}

export function Section({
  title,
  note,
  actions,
  children,
  className = '',
}: {
  title: string
  note?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
}) {
  const id = useId()
  return (
    <section aria-labelledby={id} className={`panel min-w-0 p-4 sm:p-5 ${className}`}>
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1 basis-56">
          <h2 id={id} className="font-semibold">
            {title}
          </h2>
          {note && <p className="mt-0.5 max-w-[75ch] text-sm text-muted">{note}</p>}
        </div>
        {actions}
      </div>
      {children}
    </section>
  )
}

export interface TableData {
  head: string[]
  rows: (string | number)[][]
}

/** A chart section whose data can also be read as a table. */
export function ChartSection({
  title,
  note,
  table,
  children,
  className,
}: {
  title: string
  note?: ReactNode
  table: TableData
  children: ReactNode
  className?: string
}) {
  const [asTable, setAsTable] = useState(false)
  return (
    <Section
      title={title}
      note={note}
      className={className}
      actions={
        <button
          type="button"
          className="btn !h-8 !px-2.5 !text-[13px]"
          aria-pressed={asTable}
          aria-label={`${asTable ? 'Show chart' : 'Show table'}: ${title}`}
          onClick={() => setAsTable(!asTable)}
        >
          <Table2 size={15} aria-hidden /> {asTable ? 'Chart' : 'Table'}
        </button>
      }
    >
      {asTable ? (
        <TableScroll label={title} maxHeight={320}>
          <table className="data-table">
            <thead>
              <tr>
                {table.head.map((h, i) => (
                  <th key={h} className={i ? 'num' : ''}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {table.rows.map((row, i) => (
                <tr key={i}>
                  {row.map((cell, j) => (
                    <td key={j} className={j ? 'num' : ''}>
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
      ) : (
        children
      )}
    </Section>
  )
}

/** Scrollable region that keyboard users can focus. */
export function TableScroll({
  label,
  children,
  maxHeight,
}: {
  label: string
  children: ReactNode
  maxHeight?: number
}) {
  return (
    <div
      role="region"
      aria-label={label}
      tabIndex={0}
      className="relative overflow-auto [&_thead]:sticky [&_thead]:top-0 [&_thead]:z-10 [&_thead]:bg-surface"
      style={{ maxHeight }}
    >
      {children}
    </div>
  )
}

export function Legend({ items }: { items: { label: string; color: string; dashed?: boolean }[] }) {
  return (
    <ul className="mb-2 flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-2">
          <span
            aria-hidden
            className="w-4"
            style={{ borderTop: `${item.dashed ? '2px dashed' : '3px solid'} ${item.color}` }}
          />
          {item.label}
        </li>
      ))}
    </ul>
  )
}

/** Key figures in one bordered strip. */
export function Figures({
  items,
}: {
  items: { label: string; value: ReactNode; detail?: ReactNode }[]
}) {
  return (
    <dl className="panel grid grid-cols-2 gap-px overflow-hidden !bg-line lg:grid-cols-4">
      {items.map((item) => (
        <div key={item.label} className="bg-surface p-4 sm:px-5">
          <dt className="text-sm text-muted">{item.label}</dt>
          <dd className="mt-0.5 text-2xl font-semibold tracking-tight">{item.value}</dd>
          {item.detail && <dd className="mt-0.5 text-sm text-muted">{item.detail}</dd>}
        </div>
      ))}
    </dl>
  )
}

const BAND_ICON = { critical: OctagonAlert, high: TriangleAlert, medium: Wrench, low: CircleCheck }
export const BAND_LABEL: Record<Band, string> = {
  critical: 'Critical',
  high: 'High',
  medium: 'Medium',
  low: 'Low',
}

export function BandTag({ band }: { band: Band }) {
  const Icon = BAND_ICON[band]
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
      <Icon size={16} aria-hidden style={{ color: `var(--${band})` }} />
      {BAND_LABEL[band]}
    </span>
  )
}

export function Notice({
  tone = 'info',
  title,
  children,
}: {
  tone?: 'info' | 'warn'
  title?: string
  children: ReactNode
}) {
  const Icon = tone === 'warn' ? AlertTriangle : Info
  return (
    <div
      className={`flex gap-3 rounded-lg px-4 py-3 text-sm ${
        tone === 'warn' ? 'bg-warn-bg text-warn-ink' : 'bg-accent-soft text-ink'
      }`}
    >
      <Icon size={18} aria-hidden className="mt-px shrink-0" />
      <div className="max-w-[90ch]">
        {title && <strong className="font-semibold">{title} </strong>}
        {children}
      </div>
    </div>
  )
}

/** Render loaded data, or an explicit loading or error state. */
export function Loaded<T>({
  state,
  children,
}: {
  state: Async<T>
  children: (data: T) => ReactNode
}) {
  if (state.error)
    return (
      <div role="alert" className="panel flex flex-wrap items-center gap-4 p-5">
        <AlertTriangle size={20} aria-hidden style={{ color: 'var(--critical)' }} />
        <p className="min-w-0 flex-1 basis-60">{state.error}</p>
        <button type="button" className="btn" onClick={state.retry}>
          <RotateCw size={16} aria-hidden /> Try again
        </button>
      </div>
    )
  if (!state.data)
    return (
      <p role="status" className="flex items-center gap-2 p-5 text-muted">
        <LoaderCircle size={18} aria-hidden className="animate-spin" /> Loading
      </p>
    )
  return (
    <div aria-busy={state.loading} className={state.loading ? 'opacity-60' : ''}>
      {children(state.data)}
    </div>
  )
}

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="grid gap-1 text-sm">
      <span className="text-muted">{label}</span>
      {children}
    </label>
  )
}

export function ModelSelect() {
  const meta = useMeta()
  const { model, setModel } = useSelection()
  return (
    <Field label="RUL model">
      <select className="control" value={model} onChange={(e) => setModel(e.target.value)}>
        {meta.models.map((m) => (
          <option key={m.id} value={m.id}>
            {m.label}
            {m.id === meta.selected_model ? ' (selected by validation)' : ''}
          </option>
        ))}
      </select>
    </Field>
  )
}

export function EngineSelect({ ids }: { ids: number[] }) {
  const { engine, setEngine } = useSelection()
  const index = ids.indexOf(engine)
  const step = (delta: number) => setEngine(ids[(index + delta + ids.length) % ids.length]!)
  return (
    <div className="flex items-end gap-1.5">
      <button
        type="button"
        className="btn !px-2"
        aria-label="Previous engine"
        onClick={() => step(-1)}
      >
        <ChevronLeft size={18} aria-hidden />
      </button>
      <Field label="Engine">
        <select
          className="control"
          value={index < 0 ? '' : engine}
          onChange={(e) => setEngine(Number(e.target.value))}
        >
          {index < 0 && <option value="">Select</option>}
          {ids.map((id) => (
            <option key={id} value={id}>
              Engine {id}
            </option>
          ))}
        </select>
      </Field>
      <button type="button" className="btn !px-2" aria-label="Next engine" onClick={() => step(1)}>
        <ChevronRight size={18} aria-hidden />
      </button>
    </div>
  )
}

export function External({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="inline-flex items-center gap-0.5 break-all text-accent underline underline-offset-2"
    >
      {children}
      <ArrowUpRight size={14} aria-hidden className="shrink-0" />
    </a>
  )
}
