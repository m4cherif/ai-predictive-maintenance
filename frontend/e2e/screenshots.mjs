// Capture README screenshots from a running app.
// Usage: node e2e/screenshots.mjs <base-url> <output-dir> [channel]
import { mkdir } from 'node:fs/promises'
import { chromium } from '@playwright/test'

const [base = 'http://localhost:4173', out = '../docs/screenshots', channel] = process.argv.slice(2)
const shots = [
  ['fleet-overview', '/', 'light', 1440, 1000],
  ['engine-explorer', '/engine?engine=34', 'light', 1440, 1300],
  ['rul-prediction', '/rul?engine=34', 'light', 1440, 1200],
  ['anomaly-detection', '/anomalies?engine=34', 'dark', 1440, 1250],
  ['maintenance-planning', '/maintenance', 'light', 1440, 1250],
  ['model-performance', '/performance', 'light', 1440, 1400],
  ['methodology', '/methodology', 'light', 1440, 1200],
  ['fleet-overview-dark', '/', 'dark', 1440, 1000],
  ['mobile-rul', '/rul?engine=34', 'light', 412, 900],
  ['mobile-maintenance', '/maintenance', 'dark', 412, 900],
]
await mkdir(out, { recursive: true })
const browser = await chromium.launch({ channel })
for (const [name, route, theme, width, height] of shots) {
  const page = await browser.newPage({ viewport: { width, height } })
  await page.addInitScript((t) => localStorage.setItem('theme', t), theme)
  await page.goto(`${base}/#${route}`)
  await page.locator('.recharts-surface').first().waitFor()
  await page.getByText('Loading', { exact: true }).waitFor({ state: 'detached' })
  await page.waitForTimeout(300)
  await page.screenshot({ path: `${out}/${name}.png` })
  if (process.env.FULL) await page.screenshot({ path: `${out}/${name}-full.png`, fullPage: true })
  await page.close()
}
await browser.close()
