import { describe, expect, it } from 'vitest'
import { checkpointCount, estimateSteps, optimizerUpdates } from './steps'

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
