import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// `--mode static` builds the precomputed demo: it serves public-static/demo/*.json
// and never contacts an API. The default build talks to FastAPI at /api/v1.
export default defineConfig(({ mode }) => ({
  base: './',
  plugins: [react(), tailwindcss()],
  publicDir: mode === 'static' ? 'public-static' : false,
  build: {
    outDir: mode === 'static' ? 'dist-static' : 'dist',
    chunkSizeWarningLimit: 900,
  },
  server: {
    port: 5173,
    proxy: { '/api': process.env.PDM_API ?? 'http://127.0.0.1:8000' },
  },
  test: {
    environment: 'jsdom',
    setupFiles: './src/test/setup.ts',
    include: ['src/**/*.test.{ts,tsx}'],
  },
}))
