import { readFile } from 'node:fs/promises'
import { expect, type Page, test } from '@playwright/test'

const STATIC = !process.env.E2E_BASE_URL
const PAGES = [
  ['/', 'Fleet overview'],
  ['/engine', 'Engine explorer'],
  ['/rul', 'RUL prediction'],
  ['/anomalies', 'Anomaly detection'],
  ['/maintenance', 'Maintenance planning'],
  ['/performance', 'Model performance'],
  ['/methodology', 'Data & methodology'],
] as const

let problems: string[]
test.beforeEach(({ page }) => {
  problems = []
  page.on('console', (m) => {
    if (m.type() === 'error' || m.type() === 'warning') problems.push(m.text())
  })
  page.on('pageerror', (e) => problems.push(e.message))
  page.on('requestfailed', (r) => {
    // Leaving a page can cancel its pending requests; that is not a fault.
    if (r.failure()?.errorText !== 'net::ERR_ABORTED') problems.push(r.url())
  })
})
test.afterEach(() => expect(problems).toEqual([]))

async function open(page: Page, route: string, heading: string) {
  await page.goto(`/#${route}`)
  await expect(page.getByRole('heading', { level: 1, name: heading })).toBeVisible()
  await expect(page.getByText('Loading', { exact: true })).toHaveCount(0)
}

async function menu(page: Page) {
  const toggle = page.getByRole('button', { name: 'Open menu' })
  if (await toggle.isVisible()) await toggle.click()
}

const figure = (page: Page, label: string | RegExp) =>
  page.locator('dl > div').filter({ hasText: label }).locator('dd').first()

for (const [route, heading] of PAGES) {
  for (const theme of ['light', 'dark'] as const) {
    test(`${heading} renders in ${theme} mode without overflow`, async ({ page }) => {
      await page.addInitScript((t) => localStorage.setItem('theme', t), theme)
      await open(page, route, heading)
      await expect(page.locator('html')).toHaveAttribute('data-theme', theme)
      await expect(page.locator('.recharts-surface').first()).toBeVisible()
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      )
      expect(overflow).toBeLessThanOrEqual(0)
    })
  }
}

test('navigation reaches every page and keeps the selected engine', async ({ page }) => {
  await open(page, '/engine?engine=3', 'Engine explorer')
  for (const [, heading] of PAGES) {
    await menu(page)
    await page.getByRole('navigation').getByRole('link', { name: heading }).click()
    await expect(page.getByRole('heading', { level: 1, name: heading })).toBeVisible()
    expect(page.url()).toContain('engine=3')
  }
})

test('theme toggle switches and persists', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' })
  await open(page, '/', 'Fleet overview')
  await menu(page)
  await page.getByRole('button', { name: 'Dark mode' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
})

test('execution mode is labelled', async ({ page }) => {
  await open(page, '/', 'Fleet overview')
  await expect(page.getByText('Precomputed demo.')).toHaveCount(STATIC ? 1 : 0)
})

test('fleet table filters and opens an engine', async ({ page }) => {
  await open(page, '/', 'Fleet overview')
  const table = page.getByRole('region', { name: 'Fleet table' })
  const all = await table.locator('tbody tr').count()
  await page.getByLabel('Search by engine number').fill('4')
  await expect(async () => {
    expect(await table.locator('tbody tr').count()).toBeLessThan(all)
  }).toPass()
  await table.getByRole('button', { name: 'Engine 4', exact: true }).click()
  await expect(page.getByRole('heading', { level: 1, name: 'Engine explorer' })).toBeVisible()
  await expect(page.getByRole('combobox', { name: 'Engine', exact: true })).toHaveValue('4')
})

test('changing the model changes fleet predictions', async ({ page }) => {
  await open(page, '/', 'Fleet overview')
  const value = figure(page, 'Median predicted RUL')
  const before = await value.textContent()
  await page.getByLabel('RUL model').selectOption('median')
  await expect(value).not.toHaveText(before!)
})

test('engine explorer controls', async ({ page }) => {
  await open(page, '/engine?engine=2', 'Engine explorer')
  const charts = page.getByRole('group', { name: /over observed cycles/ })
  const start = await charts.count()
  await page.getByRole('button', { name: 'T24', exact: true }).click()
  await expect(charts).toHaveCount(start + 1)
  await page.getByLabel('Rolling window').selectOption('20')
  await expect(page.getByText('(20 cycles)').first()).toBeVisible()
  await page.getByRole('button', { name: 'Next engine' }).click()
  await expect(page.getByRole('combobox', { name: 'Engine', exact: true })).toHaveValue('3')
  await page.getByRole('button', { name: /^Show table: T24/ }).click()
  await expect(page.getByRole('columnheader', { name: 'Mean (20)' })).toBeVisible()
})

test('RUL page compares models and explains the prediction', async ({ page }) => {
  await open(page, '/rul?engine=1', 'RUL prediction')
  await page.getByLabel('Compare all trained models').check()
  await expect(page.locator('.recharts-line')).toHaveCount(4)
  await page.getByRole('button', { name: /^Show table: Why XGBoost/ }).click()
  const rows = page.getByRole('region', { name: /^Why XGBoost/ }).last().locator('tbody tr')
  const cells = await rows.locator('td:nth-child(2)').allTextContents()
  const numbers = cells.map((c) => Number(c.replace('−', '-').replace('+', '')))
  const total = numbers.slice(0, -1).reduce((a, b) => a + b, 0)
  expect(Math.abs(total - numbers.at(-1)!)).toBeLessThan(1) // rounded to one decimal
})

test('anomaly threshold changes the flagged count', async ({ page }) => {
  await open(page, '/anomalies?engine=1', 'Anomaly detection')
  const ranking = page.getByRole('region', { name: 'Fleet anomaly ranking' })
  const flagged = async () =>
    (await ranking.locator('tbody td:nth-child(3)').allTextContents())
      .map((t) => Number(t.split(' ')[0]))
      .reduce((a, b) => a + b, 0)
  await page.getByLabel('Flag threshold').selectOption('0.995')
  const strict = await flagged()
  await page.getByLabel('Flag threshold').selectOption('0.9')
  expect(await flagged()).toBeGreaterThan(strict)
})

test('maintenance rules, scenarios and CSV export', async ({ page }) => {
  await open(page, '/maintenance', 'Maintenance planning')
  const queued = Number(await figure(page, 'Engines to inspect').textContent())
  await page.getByLabel('Engines per period').fill('1')
  await expect(figure(page, 'Planning periods')).toHaveText(String(queued))

  await page.getByLabel('Scenario name').fill('One at a time')
  await page.getByRole('button', { name: 'Save current rules' }).click()
  await expect(page.getByRole('cell', { name: 'One at a time', exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Remove One at a time' }).click()
  await expect(page.getByRole('cell', { name: 'One at a time', exact: true })).toHaveCount(0)

  const download = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export CSV' }).click()
  const csv = await readFile(await (await download).path(), 'utf8')
  expect(csv.trim().split('\r\n')).toHaveLength(queued + 1)
  expect(csv).toContain('rank,engine_id,risk_band')

  await page.getByLabel('High up to').fill('500')
  await expect(page.getByRole('alert')).toContainText('Thresholds must increase')
  await page.getByRole('button', { name: 'Reset' }).click()
  await expect(page.getByRole('alert')).toHaveCount(0)
  await expect(page.getByLabel('High up to')).toHaveValue('50')
})

test('performance page switches the analysed model', async ({ page }) => {
  await open(page, '/performance', 'Model performance')
  await page.getByRole('combobox', { name: 'Model', exact: true }).selectOption('median')
  await page.getByRole('button', { name: 'Show table: Predicted and actual RUL' }).click()
  const cells = page.getByRole('region', { name: 'Predicted and actual RUL' }).last()
  const predicted = await cells.locator('tbody td:nth-child(3)').allTextContents()
  expect(new Set(predicted).size).toBe(1) // the baseline predicts a constant
})

test('operational pages never request ground truth', async ({ page }) => {
  const urls: string[] = []
  page.on('request', (r) => urls.push(r.url()))
  for (const [route, heading] of PAGES.slice(0, 5)) await open(page, route, heading)
  expect(urls.filter((u) => u.includes('performance'))).toEqual([])
})
