import { describe, expect, it } from 'vitest'
import { checkpointCount, estimateSteps, optimizerUpdates, stepsSummary } from './steps'

describe('estimateSteps', () => {
  it('is samples x repeat x epochs', () => {
    expect(estimateSteps(56, 50, 5)).toBe(14000)
    expect(estimateSteps(10, 3, 2)).toBe(60)
  })
})

describe('optimizerUpdates', () => {
  it('divides the steps by the accumulation, rounding up', () => {
    expect(optimizerUpdates(60, 8)).toBe(8)
    expect(optimizerUpdates(60, 1)).toBe(60)
  })
})

describe('checkpointCount', () => {
  it('counts step files, including the final one, when saving every N steps', () => {
    expect(checkpointCount(14000, 500, 5)).toBe(28)
    expect(checkpointCount(1100, 500, 5)).toBe(3)
  })
  it('counts one file per epoch when saving by epoch', () => {
    expect(checkpointCount(60, 0, 3)).toBe(3)
  })
})

describe('stepsSummary', () => {
  const inputs = { count: 10, repeat: 3, epochs: 2, saveSteps: 0, accumulation: 1 }

  it('reads steps and checkpoints, adding updates only when accumulating', () => {
    expect(stepsSummary(inputs)).toBe('预计 60 步 · 将保存 2 个 checkpoint')
    expect(stepsSummary({ ...inputs, saveSteps: 25, accumulation: 8 })).toBe('预计 60 步 · 将保存 3 个 checkpoint · 参数更新 8 次')
  })

  it('shows a dash instead of NaN while a field is blank', () => {
    expect(stepsSummary({ ...inputs, repeat: NaN })).toBe('预计 — 步')
    expect(stepsSummary({ ...inputs, saveSteps: NaN })).toBe('预计 — 步')
    expect(stepsSummary({ ...inputs, accumulation: NaN })).toBe('预计 — 步')
    expect(stepsSummary({ ...inputs, epochs: 0 })).toBe('预计 — 步')
  })
})
