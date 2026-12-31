import { defineConfig, devices } from '@playwright/test'

// Default: test the static build. Set E2E_BASE_URL to test a running FastAPI instance,
// and E2E_CHANNEL (for example "msedge") to use an installed browser.
const external = process.env.E2E_BASE_URL
const channel = process.env.E2E_CHANNEL

export default defineConfig({
  testDir: './e2e',
  workers: 2,
  forbidOnly: Boolean(process.env.CI),
  retries: 0,
  reporter: 'list',
  use: { baseURL: external ?? 'http://localhost:4173', channel, trace: 'retain-on-failure' },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], channel, viewport: { width: 1440, height: 900 } } },
    { name: 'mobile', use: { ...devices['Pixel 7'], channel } },
  ],
  webServer: external
    ? undefined
    : { command: 'npm run preview:static', url: 'http://localhost:4173', reuseExistingServer: false },
})
