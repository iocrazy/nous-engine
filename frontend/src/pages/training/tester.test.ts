import { describe, expect, it } from 'vitest'
import { emptyLora, loraLabel, testBody, testProblem, type TesterForm } from './tester'

const RUN = 'r'.repeat(32)
const form: TesterForm = {
  name: '  对比  ',
  loras: [
    { source: 'run', run: RUN, checkpoint: 'epoch-0.safetensors', file: 'qwen2.1/ignored.safetensors', strength: 0.6 },
    { source: 'file', run: RUN, checkpoint: 'epoch-1.safetensors', file: 'qwen2.1/style.safetensors', strength: 1 },
  ],
  prompt: '  a cat  ', seed: 7, size: 1024, steps: 30, inputs: null,
}

describe('testBody', () => {
  it('sends only the keys of each LoRA’s chosen source', () => {
    const body = testBody(form)
    expect(body.loras[0]).toEqual({ run: RUN, checkpoint: 'epoch-0.safetensors', strength: 0.6 })
    expect(body.loras[1]).toEqual({ file: 'qwen2.1/style.safetensors', strength: 1 })
  })

  it('trims name and prompt and sends no inputs when none are uploaded', () => {
    const body = testBody(form)
    expect(body).toMatchObject({ name: '对比', prompt: 'a cat', seed: 7, size: 1024, steps: 30 })
    expect('inputs_token' in body).toBe(false)
    expect('inputs_run' in body).toBe(false)
  })

  it('falls back to a default name', () => {
    expect(testBody({ ...form, name: '   ' }).name).toBe('LoRA 测试')
  })

  it('sends the uploaded inputs together with their owning run', () => {
    const body = testBody({ ...form, inputs: { run: 'e'.repeat(32), token: 't'.repeat(32), files: ['a.png'] } })
    expect(body).toMatchObject({ inputs_token: 't'.repeat(32), inputs_run: 'e'.repeat(32) })
  })
})

describe('testProblem', () => {
  it('needs at least one LoRA', () => {
    expect(testProblem({ loras: [], prompt: 'x' })).toBe('至少选择一个 LoRA')
  })

  it('needs every row to name its LoRA', () => {
    expect(testProblem({ loras: [emptyLora()], prompt: 'x' })).toBe('至少选择一个 LoRA')
    expect(testProblem({ loras: [{ ...emptyLora(), run: RUN }], prompt: 'x' })).toBe('至少选择一个 LoRA')
    expect(testProblem({ loras: [{ ...emptyLora(), source: 'file' }], prompt: 'x' })).toBe('至少选择一个 LoRA')
  })

  it('needs a prompt', () => {
    expect(testProblem({ loras: form.loras, prompt: '  ' })).toBe('提示词未填写')
  })

  it('keeps strengths within 0–2', () => {
    expect(testProblem({ loras: [{ ...form.loras[0], strength: 2.5 }], prompt: 'x' })).toBe('强度需在 0–2 之间')
    expect(testProblem({ loras: [{ ...form.loras[0], strength: -0.1 }], prompt: 'x' })).toBe('强度需在 0–2 之间')
    expect(testProblem({ loras: [{ ...form.loras[0], strength: Number.NaN }], prompt: 'x' })).toBe('强度需在 0–2 之间')
    expect(testProblem({ loras: [{ ...form.loras[0], strength: 0 }], prompt: 'x' })).toBeNull()
  })

  it('refuses the same LoRA twice, whatever the strengths', () => {
    expect(testProblem({ loras: [form.loras[0], { ...form.loras[0], strength: 1 }], prompt: 'x' }))
      .toBe('同一个 LoRA 不能选两次')
    expect(testProblem({ loras: [form.loras[1], { ...form.loras[1], run: 'x' }], prompt: 'x' }))
      .toBe('同一个 LoRA 不能选两次')
    expect(testProblem(form)).toBeNull()
  })
})

describe('loraLabel', () => {
  const runs = [{ id: RUN, name: '猫猫风格' }]
  it('names a checkpoint by its training run, a library LoRA by its file, with the strength', () => {
    expect(loraLabel({ run: RUN, checkpoint: 'step-500.safetensors', strength: 0.6 }, runs)).toBe('猫猫风格 · step-500 × 0.6')
    expect(loraLabel({ file: 'qwen2.1/style.safetensors', strength: 1 }, runs)).toBe('qwen2.1/style.safetensors × 1')
  })

  it('still names a checkpoint whose run is no longer listed', () => {
    expect(loraLabel({ run: 'x'.repeat(32), checkpoint: 'epoch-0.safetensors', strength: 0 }, runs))
      .toBe('任务 xxxxxxxx · epoch-0 × 0')
  })
})
