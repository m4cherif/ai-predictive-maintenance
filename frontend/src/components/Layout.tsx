import {
  Activity,
  BookOpen,
  ChartSpline,
  ClipboardList,
  Database,
  Gauge,
  Menu,
  Moon,
  Radar,
  Server,
  Sun,
  Target,
  X,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router'
import { IS_STATIC } from '../lib/api'
import { useMeta, useTheme } from '../lib/hooks'
import { Notice } from './ui'

const NAV = [
  {
    heading: 'Operations',
    links: [
      { to: '/', label: 'Fleet overview', icon: Gauge },
      { to: '/engine', label: 'Engine explorer', icon: Activity },
      { to: '/rul', label: 'RUL prediction', icon: ChartSpline },
      { to: '/anomalies', label: 'Anomaly detection', icon: Radar },
      { to: '/maintenance', label: 'Maintenance planning', icon: ClipboardList },
    ],
  },
  {
    heading: 'Evaluation',
    links: [
      { to: '/performance', label: 'Model performance', icon: Target },
      { to: '/methodology', label: 'Data & methodology', icon: BookOpen },
    ],
  },
]

export function Layout() {
  const meta = useMeta()
  const { theme, toggle } = useTheme()
  const { search, pathname } = useLocation()
  const [open, setOpen] = useState(false)

  useEffect(() => {
    setOpen(false)
    window.scrollTo(0, 0)
  }, [pathname])

  useEffect(() => {
    if (!open) return
    const close = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [open])

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[248px_minmax(0,1fr)]">
      <a
        href="#main"
        onClick={(e) => {
          e.preventDefault()
          document.getElementById('main')?.focus()
        }}
        className="btn sr-only focus:not-sr-only focus:!fixed focus:left-3 focus:top-3 focus:z-50"
      >
        Skip to content
      </a>
      <aside className="z-30 bg-nav text-slate-200 max-lg:sticky max-lg:top-0 lg:sticky lg:top-0 lg:flex lg:h-screen lg:flex-col lg:overflow-y-auto">
        <div className="flex items-center justify-between gap-3 px-5 py-3 lg:py-5">
          <div>
            <p className="font-semibold leading-tight text-white">Engine Predictive Maintenance</p>
            <p className="text-[13px] text-slate-400">
              {meta.data_source === 'nasa' ? 'NASA C-MAPSS FD001' : 'Synthetic test data'}
            </p>
          </div>
          <button
            type="button"
            className="rounded-md p-2 text-white hover:bg-white/10 lg:hidden"
            aria-expanded={open}
            aria-controls="nav"
            aria-label={open ? 'Close menu' : 'Open menu'}
            onClick={() => setOpen(!open)}
          >
            {open ? <X aria-hidden /> : <Menu aria-hidden />}
          </button>
        </div>
        <nav
          id="nav"
          aria-label="Main"
          className={`${open ? 'block' : 'hidden'} px-3 pb-3 max-lg:absolute max-lg:inset-x-0 max-lg:bg-nav max-lg:shadow-xl lg:block lg:flex-1`}
        >
          {NAV.map((group) => (
            <div key={group.heading} className="mb-4">
              <p className="px-2 pb-1 text-[13px] text-slate-400">{group.heading}</p>
              {group.links.map(({ to, label, icon: Icon }) => (
                <NavLink
                  key={to}
                  to={{ pathname: to, search }}
                  end={to === '/'}
                  className={({ isActive }) =>
                    `flex items-center gap-3 rounded-md px-2 py-2 text-[15px] ${
                      isActive
                        ? 'bg-[#24446f] font-medium text-white'
                        : 'text-slate-300 hover:bg-white/8 hover:text-white'
                    }`
                  }
                >
                  <Icon size={18} aria-hidden /> {label}
                </NavLink>
              ))}
            </div>
          ))}
          <button
            type="button"
            onClick={toggle}
            className="flex w-full items-center gap-3 rounded-md px-2 py-2 text-[15px] text-slate-300 hover:bg-white/8 hover:text-white"
          >
            {theme === 'dark' ? <Sun size={18} aria-hidden /> : <Moon size={18} aria-hidden />}
            {theme === 'dark' ? 'Light mode' : 'Dark mode'}
          </button>
        </nav>
        <p className="hidden items-start gap-2 border-t border-white/10 px-5 py-4 text-[13px] text-slate-400 lg:flex">
          {IS_STATIC ? (
            <Database size={16} aria-hidden className="mt-0.5 shrink-0" />
          ) : (
            <Server size={16} aria-hidden className="mt-0.5 shrink-0" />
          )}
          <span>
            {IS_STATIC ? 'Static demo, precomputed' : 'Live API, model inference'}
            <br />
            Artifacts {meta.artifact_version}
          </span>
        </p>
      </aside>
      <div className="flex min-w-0 flex-col">
        <main
          id="main"
          tabIndex={-1}
          className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 outline-none sm:px-6 lg:px-8"
        >
          <div className="mb-6 grid gap-3 empty:hidden">
            {meta.data_source === 'synthetic' && (
              <Notice tone="warn" title="Synthetic data.">
                These values come from invented test fixtures, not from NASA C-MAPSS.
              </Notice>
            )}
            {IS_STATIC && (
              <Notice title="Precomputed demo.">
                Predictions were exported from the trained models on {meta.created_utc.slice(0, 10)}
                . No model runs in this page.
              </Notice>
            )}
          </div>
          <Outlet />
        </main>
        <footer className="border-t border-line px-4 py-4 text-sm text-muted sm:px-6 lg:px-8">
          Research and educational demonstration on simulated data. Not certified aviation
          maintenance software. Built by{' '}
          <a className="text-accent underline" href="https://github.com/m4cherif">
            Mohamed Cherif
          </a>
          .
        </footer>
      </div>
    </div>
  )
}
