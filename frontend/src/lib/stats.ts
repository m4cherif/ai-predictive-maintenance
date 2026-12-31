export interface Rolling {
  mean: number
  std: number
}

/** Trailing window statistics. Early positions use the observations available so far. */
export function rolling(values: number[], window: number): Rolling[] {
  return values.map((_, i) => {
    const slice = values.slice(Math.max(0, i - window + 1), i + 1)
    const mean = slice.reduce((a, b) => a + b, 0) / slice.length
    const variance = slice.reduce((a, b) => a + (b - mean) ** 2, 0) / slice.length
    return { mean, std: Math.sqrt(variance) }
  })
}

/** Same rule as anomaly.persistent in Python, evaluated at the last observation. */
export function trailingFlags(flags: boolean[], window: number): number {
  return flags.slice(-window).filter(Boolean).length
}

export interface Bin {
  from: number
  to: number
  count: number
}

export function histogram(values: number[], width: number): Bin[] {
  if (!values.length) return []
  const lo = Math.floor(Math.min(...values) / width)
  const hi = Math.floor(Math.max(...values) / width)
  const bins = Array.from({ length: hi - lo + 1 }, (_, i) => ({
    from: (lo + i) * width,
    to: (lo + i + 1) * width,
    count: 0,
  }))
  for (const v of values) bins[Math.floor(v / width) - lo]!.count += 1
  return bins
}

/** Evenly spaced round axis ticks that cover [lo, hi]. */
export function niceTicks(lo: number, hi: number, target = 5): number[] {
  const span = hi - lo || Math.abs(hi) || 1
  const raw = span / target
  const power = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw * 0.999)!
  const first = Math.floor(lo / step + 1e-9)
  const last = Math.max(first + 1, Math.ceil(hi / step - 1e-9))
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)))
}

export const rmse = (errors: number[]) =>
  Math.sqrt(errors.reduce((a, e) => a + e * e, 0) / errors.length)

export const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length
