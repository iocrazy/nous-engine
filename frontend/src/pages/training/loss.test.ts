import { describe, expect, it } from 'vitest'
import { learningRate, lrSettings, smooth } from './loss'

describe('smooth', () => {
  it('is the raw loss at factor 0', () => {
    expect(smooth([{ step: 1, loss: 1 }, { step: 2, loss: 0 }], 0)[1].smoothed).toBe(0)
  })

  it('does not pull the first point towards 0 (bias correction)', () => {
    expect(smooth([{ step: 1, loss: 1 }, { step: 2, loss: 1 }], 0.9)[0].smoothed).toBeCloseTo(1)
    expect(smooth([{ step: 1, loss: 1 }, { step: 2, loss: 1 }], 0.9)[1].smoothed).toBeCloseTo(1)
  })

  it('keeps step and loss, and moves towards new values gradually', () => {
    const result = smooth([{ step: 3, loss: 2 }, { step: 4, loss: 0 }], 0.5)
    expect(result[0]).toEqual({ step: 3, loss: 2, smoothed: 2 })
    // last = (0.5·(0.5·0 + 0.5·2) + 0.5·0) = 0.5; debias 1 − 0.25 = 0.75 → 2/3
    expect(result[1].smoothed).toBeCloseTo(2 / 3)
  })

  it('clamps the factor to 0–0.99', () => {
    const points = [{ step: 1, loss: 1 }, { step: 2, loss: 0 }]
    expect(smooth(points, -1)[1].smoothed).toBe(0)
    expect(smooth(points, 5)[1].smoothed).toBeCloseTo(smooth(points, 0.99)[1].smoothed)
  })

  it('returns [] for no points', () => {
    expect(smooth([], 0.6)).toEqual([])
  })
})

describe('learningRate', () => {
  it('warms up linearly per parameter update, then stays constant', () => {
    expect(learningRate(1, 1e-4, 5, 1)).toBeCloseTo(2e-5)
    expect(learningRate(5, 1e-4, 5, 1)).toBeCloseTo(1e-4)
    expect(learningRate(50, 1e-4, 5, 1)).toBeCloseTo(1e-4)
  })

  it('counts updates, not steps, under gradient accumulation', () => {
    expect(learningRate(8, 1e-4, 5, 4)).toBeCloseTo(4e-5) // 第 8 步属于第 2 次更新
    expect(learningRate(4, 1e-4, 5, 4)).toBeCloseTo(2e-5)
  })

  it('is the full rate from the first step without warm-up', () => {
    expect(learningRate(1, 1e-4, 0, 1)).toBeCloseTo(1e-4)
  })
})

describe('lrSettings', () => {
  it('reads the run spec, falling back to the defaults for keys an old spec lacks', () => {
    expect(lrSettings({ learning_rate: 2e-4, warm_up_steps: 10, gradient_accumulation_steps: 4 }))
      .toEqual({ lr: 2e-4, warmUp: 10, accumulation: 4 })
    expect(lrSettings({})).toEqual({ lr: 1e-4, warmUp: 5, accumulation: 1 })
    expect(lrSettings(undefined)).toEqual({ lr: 1e-4, warmUp: 5, accumulation: 1 })
    expect(lrSettings({ learning_rate: 'x', warm_up_steps: null })).toEqual({ lr: 1e-4, warmUp: 5, accumulation: 1 })
  })
})
