import { describe, expect, it } from 'vitest'
import parity from '../../../tests/fixtures/planner_parity.json'
import { buildPlan, planCsv, riskBand, rulesError } from './planner'
import type { Rules } from './types'

describe('planner parity with the Python implementation', () => {
  it.each(parity.cases.map((c, i) => [i, c] as const))('case %i', (_, c) => {
    const plan = buildPlan(parity.engines, c.rules as Rules)
    const { assumptions: _a, ...expected } = c.plan
    const { assumptions: _b, ...actual } = plan
    expect(actual).toEqual(expected)
    expect(planCsv(plan)).toBe(c.csv)
  })
})

describe('rules', () => {
  const rules = parity.cases[0]!.rules as Rules
  it('treats thresholds as inclusive', () => {
    expect(riskBand(20, false, rules)).toEqual(['critical', false])
    expect(riskBand(20.01, false, rules)).toEqual(['high', false])
  })
  it('explains invalid input', () => {
    expect(rulesError(rules)).toBeNull()
    expect(rulesError({ ...rules, critical_rul: 60 })).toMatch(/increase/)
    expect(rulesError({ ...rules, capacity_per_period: 0 })).toMatch(/Capacity/)
    expect(rulesError({ ...rules, period_cycles: 1.5 })).toMatch(/Period/)
  })
})
