import { describe, expect, it } from 'vitest'
import { comfyNodeProgress } from './comfyProgress'

describe('comfyNodeProgress', () => {
  it('labels each phase', () => {
    expect(comfyNodeProgress({ phase: 'submitting' })).toEqual({ label: '准备任务' })
    expect(comfyNodeProgress({ phase: 'making_room' })).toEqual({ label: '为出图腾显存' })
    expect(comfyNodeProgress({ phase: 'queued' })).toEqual({ label: '等待 ComfyUI' })
    expect(comfyNodeProgress({ phase: 'running', label: 'KSampler' })).toEqual({ label: 'KSampler' })
  })

  it('adds steps while running', () => {
    expect(comfyNodeProgress({ phase: 'running', step: 5, total: 20 })).toEqual({
      label: '生成中', steps: { step: 5, total: 20, percent: 25 },
    })
  })
})
