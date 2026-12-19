import { describe, expect, it } from 'vitest'
import { duration, runPace } from './pace'

const start = '2026-12-18T10:00:00Z'
const at = (minutes: number) => Date.parse(start) + minutes * 60_000

describe('runPace', () => {
  it('derives steps per minute and time left from the start time', () => {
    const pace = runPace({ step: 100, total_steps: 300, started_at: start, finished_at: null }, at(10))
    expect(pace.perMinute).toBe(10)
    expect(pace.remainingMs).toBe(20 * 60_000)
  })
  it('has no speed before the first step or without a start time', () => {
    expect(runPace({ step: 0, total_steps: 300, started_at: start, finished_at: null }, at(3)).perMinute).toBeNull()
    expect(runPace({ step: 5, total_steps: 300, started_at: null, finished_at: null }, at(3)).elapsedMs).toBeNull()
  })
  it('measures a finished run up to its end, with nothing left', () => {
    const pace = runPace({ step: 300, total_steps: 300, started_at: start, finished_at: new Date(at(30)).toISOString() }, at(90))
    expect(pace.perMinute).toBe(10)
    expect(pace.remainingMs).toBe(0)
    expect(pace.elapsedMs).toBe(30 * 60_000)
  })
})

describe('duration', () => {
  it('reads in seconds, minutes, or hours and minutes', () => {
    expect(duration(null)).toBe('—')
    expect(duration(40_000)).toBe('40 秒')
    expect(duration(12 * 60_000)).toBe('12 分')
    expect(duration(125 * 60_000)).toBe('2 小时 5 分')
  })
})
