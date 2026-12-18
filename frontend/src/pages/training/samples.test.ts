import { describe, expect, it } from 'vitest'
import {
  cellIndex, cellReady, checkpointLabel, isNotice, liveCellIndex, liveCellState, liveCheckpoints, liveFrontier, sampleName, samplesStatus,
} from './samples'

describe('sample names', () => {
  it('names base and checkpoint cells like the backend files', () => {
    expect(sampleName(null, 0)).toBe('base-p0.png')
    expect(sampleName('step-500.safetensors', 2)).toBe('step-500-p2.png')
    expect(sampleName('epoch-1.safetensors', 0)).toBe('epoch-1-p0.png')
    expect(checkpointLabel('step-1000.safetensors')).toBe('step-1000')
  })
})

describe('isNotice', () => {
  it('only a 训练已完成 prefix is a notice', () => {
    expect(isNotice('训练已完成;自动样图未能排队')).toBe(true)
    expect(isNotice('显存不足')).toBe(false)
    expect(isNotice(null)).toBe(false)
  })
})

describe('samplesStatus', () => {
  const base = { step: 3, total_steps: 8, error: null }
  it('shows progress while running and the reason on failure', () => {
    expect(samplesStatus({ ...base, status: 'running' })).toBe('生成中 3/8')
    expect(samplesStatus({ ...base, status: 'queued' })).toBe('排队中')
    expect(samplesStatus({ ...base, status: 'completed' })).toBe('已完成')
    expect(samplesStatus({ ...base, status: 'failed', error: '没有显存' })).toBe('失败:没有显存')
    expect(samplesStatus({ ...base, status: 'failed' })).toBe('失败')
  })
})

describe('cellIndex', () => {
  it('counts every base image first, then checkpoint by checkpoint', () => {
    expect(cellIndex(null, 0, 3)).toBe(0)
    expect(cellIndex(null, 2, 3)).toBe(2)
    expect(cellIndex(0, 0, 3)).toBe(3)
    expect(cellIndex(0, 2, 3)).toBe(5)
    expect(cellIndex(1, 1, 3)).toBe(7)
  })
})

describe('cellReady', () => {
  it('requests only images already written unless the run completed', () => {
    expect(cellReady({ status: 'running', step: 4 }, 3)).toBe(true)
    expect(cellReady({ status: 'running', step: 4 }, 4)).toBe(false)
    expect(cellReady({ status: 'queued', step: 0 }, 0)).toBe(false)
    expect(cellReady({ status: 'failed', step: 2 }, 1)).toBe(true)
    expect(cellReady({ status: 'cancelled', step: 2 }, 2)).toBe(false)
    expect(cellReady({ status: 'completed', step: 0 }, 9)).toBe(true)
  })
})

describe('liveCheckpoints', () => {
  it('drops the base column and names the rest like checkpoint files', () => {
    expect(liveCheckpoints(['base', 'step-500', 'step-1000'])).toEqual(['step-500.safetensors', 'step-1000.safetensors'])
    expect(liveCheckpoints(['base'])).toEqual([])
    expect(sampleName(liveCheckpoints(['base', 'epoch-0'])[0], 1)).toBe('epoch-0-p1.png')
  })
  it('keeps every column of a resumed run, which has no base', () => {
    expect(liveCheckpoints(['step-500', 'step-1000'])).toEqual(['step-500.safetensors', 'step-1000.safetensors'])
  })
})

describe('liveCellIndex', () => {
  it('counts in the order of stems, base (when present) first', () => {
    const stems = ['base', 'step-500', 'step-1000']
    expect(liveCellIndex(stems, null, 0, 2)).toBe(0)
    expect(liveCellIndex(stems, null, 1, 2)).toBe(1)
    expect(liveCellIndex(stems, 'step-500.safetensors', 0, 2)).toBe(2)
    expect(liveCellIndex(stems, 'step-1000.safetensors', 1, 2)).toBe(5)
  })
  it('starts at the first checkpoint when a resumed run has no base column', () => {
    const stems = ['step-500', 'step-1000']
    expect(liveCellIndex(stems, 'step-500.safetensors', 0, 2)).toBe(0)
    expect(liveCellIndex(stems, 'step-1000.safetensors', 1, 2)).toBe(3)
  })
})

describe('liveFrontier', () => {
  it('is the count of written images while nothing failed to load', () => {
    expect(liveFrontier(0, [])).toBe(0)
    expect(liveFrontier(4, [])).toBe(4)
  })
  it('moves past every gap below it, since images are written strictly in order', () => {
    // 2 prompts: base 0-1 written, step-500 (2-3) failed, step-1000 (4-5) written: done = 4.
    expect(liveFrontier(4, [2])).toBe(5)
    expect(liveFrontier(4, [3, 2])).toBe(6)
  })
  it('ignores failures at or beyond it (not reached yet)', () => {
    expect(liveFrontier(4, [4, 5])).toBe(4)
    // A gap below lets the next failure count too.
    expect(liveFrontier(4, [2, 4])).toBe(6)
  })
})

describe('liveCellState', () => {
  const active = { done: 4, finished: false, frontier: 4, maxLoaded: 3 }
  it('requests a cell below the frontier and waits on the rest while the run is active', () => {
    expect(liveCellState(3, active)).toBe('image')
    expect(liveCellState(4, active)).toBe('pending')
    expect(liveCellState(9, active)).toBe('pending')
  })
  it('requests every cell once the run stopped', () => {
    expect(liveCellState(9, { ...active, finished: true })).toBe('image')
  })
  it('marks a failed cell 未生成 once a later cell loaded', () => {
    expect(liveCellState(2, { ...active, frontier: 6, maxLoaded: 5, failedAt: 4 })).toBe('missing')
    // Even when it failed at an older count: a gap never fills.
    expect(liveCellState(2, { ...active, frontier: 6, maxLoaded: 5, failedAt: 2 })).toBe('missing')
  })
  it('keeps a failed cell pending until the count moves, then retries it', () => {
    expect(liveCellState(4, { ...active, frontier: 6, failedAt: 4 })).toBe('pending')
    expect(liveCellState(4, { ...active, done: 6, frontier: 6, failedAt: 4 })).toBe('image')
  })
  it('marks a failed cell 未生成 after the run stopped, but retries one that failed at an older count first', () => {
    expect(liveCellState(4, { ...active, finished: true, failedAt: 4 })).toBe('missing')
    expect(liveCellState(4, { ...active, done: 6, finished: true, failedAt: 4 })).toBe('image')
  })
})
