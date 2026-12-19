import { describe, expect, it } from 'vitest'
import { compareProblem, compareRequests, type CompareForm } from './comparePlan'
import { emptyInput, withGroup, withUpload } from './previewInput'

const RUN = 'r'.repeat(32)
const base: CompareForm = {
  source: 'run', run: RUN, checkpoints: ['epoch-0.safetensors', 'epoch-1.safetensors'], file: '', strength: 0.8,
  extras: [], prompt: ' a fox ', seed: 7, size: 768, steps: 25,
}
const ctx = { runName: '狐狸', edit: false, input: emptyInput(RUN), fileInputs: null, uploading: false }

describe('compareRequests', () => {
  it('sends one publishable checkpoint preview per ticked checkpoint', () => {
    expect(compareRequests(base, ctx)).toEqual([
      { path: `/runs/${RUN}/preview`, body: { checkpoint: 'epoch-0.safetensors', strength: 0.8, prompt: 'a fox', seed: 7, size: 768, steps: 25 } },
      { path: `/runs/${RUN}/preview`, body: { checkpoint: 'epoch-1.safetensors', strength: 0.8, prompt: 'a fox', seed: 7, size: 768, steps: 25 } },
    ])
  })

  it('turns stacked LoRAs into tests named after the run and checkpoint', () => {
    const extra = { source: 'file' as const, run: '', checkpoint: '', file: 'qwen2.1/style.safetensors', strength: 1 }
    const [first] = compareRequests({ ...base, checkpoints: ['epoch-1.safetensors'], extras: [extra] }, ctx)
    expect(first.path).toBe('/tests')
    expect(first.body).toEqual({
      name: '狐狸 · epoch-1', prompt: 'a fox', seed: 7, size: 768, steps: 25,
      loras: [{ run: RUN, checkpoint: 'epoch-1.safetensors', strength: 0.8 }, { file: 'qwen2.1/style.safetensors', strength: 1 }],
    })
  })

  it('tests a library file once, with the uploaded inputs of its owner run', () => {
    const fileInputs = { run: RUN, token: 'f'.repeat(32), files: ['a.png'] }
    const requests = compareRequests({ ...base, source: 'file', file: 'qwen2.1/x.safetensors' }, { ...ctx, fileInputs })
    expect(requests).toHaveLength(1)
    expect(requests[0].body).toMatchObject({ name: 'x.safetensors', inputs_run: RUN, inputs_token: 'f'.repeat(32) })
  })

  it('passes an edit run its snapshot group', () => {
    const [first] = compareRequests({ ...base, checkpoints: ['epoch-0.safetensors'] }, { ...ctx, edit: true, input: withGroup(RUN, '3') })
    expect(first.body).toMatchObject({ group: '3', inputs_token: null })
  })
})

describe('compareProblem', () => {
  it('names what is missing', () => {
    expect(compareProblem({ ...base, checkpoints: [] }, ctx)).toBe('至少勾选一个 checkpoint')
    expect(compareProblem({ ...base, prompt: ' ' }, ctx)).toBe('提示词未填写')
    expect(compareProblem({ ...base, source: 'file' }, ctx)).toBe('先选择 LoRA 文件')
    expect(compareProblem(base, { ...ctx, edit: true })).toBe('先选择样本组或上传输入图')
    expect(compareProblem(base, ctx)).toBeNull()
  })

  it('refuses a snapshot group once LoRAs are stacked (tests take uploads only)', () => {
    const extra = { source: 'file' as const, run: '', checkpoint: '', file: 'qwen2.1/style.safetensors', strength: 1 }
    expect(compareProblem({ ...base, extras: [extra] }, { ...ctx, edit: true, input: withGroup(RUN, '3') }))
      .toBe('叠加 LoRA 时只能用上传的输入图')
    expect(compareProblem({ ...base, extras: [extra] }, { ...ctx, edit: true, input: withUpload(RUN, 't'.repeat(32), ['a.png']) }))
      .toBeNull()
  })
})
