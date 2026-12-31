export const fixed = (value: number, digits = 1) =>
  value
    .toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })
    .replace('-', '−')

export const integer = (value: number) => Math.round(value).toLocaleString('en-US')

export const signed = (value: number, digits = 1) =>
  `${value > 0 ? '+' : value < 0 ? '−' : ''}${fixed(Math.abs(value), digits)}`

export const percent = (value: number, digits = 0) => `${fixed(value * 100, digits)}%`

export function bytes(n: number): string {
  if (n >= 1e6) return `${fixed(n / 1e6, 1)} MB`
  if (n >= 1e3) return `${fixed(n / 1e3, 1)} kB`
  return `${n} B`
}

export function download(filename: string, content: string, type = 'text/csv') {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}
