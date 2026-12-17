import { describe, expect, it } from 'vitest'
import { runPool } from './pool'

const tick = () => new Promise<void>(resolve => setTimeout(resolve, 1))

describe('runPool', () => {
  it('never exceeds the limit', async () => {
    let running = 0
    let peak = 0
    await runPool(Array.from({ length: 20 }, (_, i) => i), 3, async () => {
      running++
      peak = Math.max(peak, running)
      await tick()
      running--
    })
    expect(peak).toBe(3)
  })

  it('continues after a failing item', async () => {
    const done: number[] = []
    await runPool([1, 2, 3], 1, async item => {
      if (item === 2) throw new Error('boom')
      done.push(item)
    })
    expect(done).toEqual([1, 3])
  })

  it('stops taking new items after abort', async () => {
    const controller = new AbortController()
    const items = Array.from({ length: 10 }, (_, i) => i)
    let started = 0
    await runPool(items, 2, async () => {
      started++
      if (started === 3) controller.abort()
      await tick()
    }, controller.signal)
    expect(started).toBeLessThan(items.length)
    expect(started).toBeGreaterThanOrEqual(3)
  })

  it('starts nothing when already aborted, and clamps a bad limit to 1', async () => {
    const controller = new AbortController()
    controller.abort()
    let started = 0
    await runPool([1, 2], 2, async () => { started++ }, controller.signal)
    expect(started).toBe(0)
    await runPool([1, 2], 0, async () => { started++ })
    expect(started).toBe(2)
  })
})
