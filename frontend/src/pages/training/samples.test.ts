import { describe, expect, it } from 'vitest'
import {
  cellIndex, cellReady, checkpointLabel, isNotice, liveCellIndex, liveCellStates, liveCheckpoints, liveSampleNames, sampleName, samplesStatus,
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

describe('liveSampleNames', () => {
  it('lists every image in grid order: column by column, prompts in order', () => {
    expect(liveSampleNames(['base', 'step-3'], 2)).toEqual(['base-p0.png', 'base-p1.png', 'step-3-p0.png', 'step-3-p1.png'])
    expect(liveSampleNames(['step-3', 'step-6'], 1)).toEqual(['step-3-p0.png', 'step-6-p0.png'])
    expect(liveSampleNames(['base'], 2)).toEqual(['base-p0.png', 'base-p1.png'])
    expect(liveSampleNames(['base', 'step-3'], 0)).toEqual([])
  })
})

describe('liveCellStates', () => {
  const stems = ['base', 'step-1', 'step-2', 'step-3']
  const live = (present: string[]) => ({ prompts: ['a', 'b'], stems, done: present.length, present })

  it('shows present images and waits on the rest while the run is active', () => {
    expect(liveCellStates(live(['base-p0.png', 'base-p1.png', 'step-1-p0.png']), true)).toEqual(
      ['image', 'image', 'image', 'pending', 'pending', 'pending', 'pending', 'pending'])
  })
  it('marks a gap before a later present image 未生成, even while active', () => {
    // step-1's render failed after its first prompt; step-2 is written.
    expect(liveCellStates(live(['base-p0.png', 'base-p1.png', 'step-1-p0.png', 'step-2-p0.png']), true)).toEqual(
      ['image', 'image', 'image', 'missing', 'image', 'pending', 'pending', 'pending'])
  })
  it('marks everything absent 未生成 once the run stopped', () => {
    expect(liveCellStates(live(['base-p0.png', 'base-p1.png', 'step-2-p1.png']), false)).toEqual(
      ['image', 'image', 'missing', 'missing', 'missing', 'image', 'missing', 'missing'])
  })
  it('handles no prompts, a base-only grid and a resumed run without base', () => {
    expect(liveCellStates({ prompts: [], stems, done: 0, present: [] }, true)).toEqual([])
    expect(liveCellStates({ prompts: ['a'], stems: ['base'], done: 1, present: ['base-p0.png'] }, false)).toEqual(['image'])
    expect(liveCellStates({ prompts: ['a'], stems: ['step-1', 'step-2'], done: 1, present: ['step-2-p0.png'] }, true))
      .toEqual(['missing', 'image'])
  })
  it('ignores names that are not cells of the grid', () => {
    expect(liveCellStates({ prompts: ['a'], stems: ['base', 'step-1'], done: 1, present: ['step-9-p0.png'] }, true))
      .toEqual(['pending', 'pending'])
  })
})
