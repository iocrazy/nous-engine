import { describe, expect, it } from 'vitest'
import { cellIndex, cellReady, checkpointLabel, isNotice, sampleName, samplesStatus } from './samples'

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
