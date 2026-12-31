import { describe, expect, it } from 'vitest'
import { bytes, signed } from './format'
import { histogram, niceTicks, rmse, rolling, trailingFlags } from './stats'

describe('rolling', () => {
  it('uses only past and current values', () => {
    const a = rolling([1, 2, 3, 4], 2)
    expect(a.map((r) => r.mean)).toEqual([1, 1.5, 2.5, 3.5])
    expect(rolling([1, 2, 3, 999], 2).slice(0, 3)).toEqual(a.slice(0, 3))
    expect(a[0]!.std).toBe(0)
  })
})

describe('histogram', () => {
  it('places every value once, including negatives and edges', () => {
    const bins = histogram([-11, -10, 0, 9.9, 10], 10)
    expect(bins.map((b) => [b.from, b.count])).toEqual([
      [-20, 1],
      [-10, 1],
      [0, 2],
      [10, 1],
    ])
    expect(histogram([], 10)).toEqual([])
  })
})

it('chooses round ticks covering the range', () => {
  expect(niceTicks(0, 36)).toEqual([0, 10, 20, 30, 40])
  expect(niceTicks(0, 1)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1])
  expect(niceTicks(-32, 32, 4)).toEqual([-40, -20, 0, 20, 40])
  expect(niceTicks(5, 5).length).toBeGreaterThan(1)
})

it('counts trailing flags', () => {
  expect(trailingFlags([true, false, true, true], 3)).toBe(2)
  expect(trailingFlags([true], 5)).toBe(1)
})

it('computes rmse and formats values', () => {
  expect(rmse([3, -4])).toBeCloseTo(Math.sqrt(12.5))
  expect(signed(-2)).toBe('−2.0')
  expect(signed(0)).toBe('0.0')
  expect(bytes(1_400_000)).toBe('1.4 MB')
})
