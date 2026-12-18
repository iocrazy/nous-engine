import { describe, expect, it } from 'vitest'
import { checkpointLabel, isNotice, sampleName, samplesStatus } from './samples'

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
