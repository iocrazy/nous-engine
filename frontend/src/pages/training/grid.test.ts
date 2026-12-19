import { describe, expect, it } from 'vitest'
import { emptyInput } from './previewInput'
import { columnLabel, gridBody, gridProblem, gridPrompts, gridSummary, parseStrengths } from './grid'

const form = { run: 'r1', checkpoints: ['epoch-0.safetensors', 'epoch-1.safetensors'], strengths: '0.6, 0.8, 1.0',
  prompt: '一只猫\n\n 一座灯塔 \n' }
const input = emptyInput('r1')

describe('grid', () => {
  it('parses strengths with commas, spaces or Chinese separators', () => {
    expect(parseStrengths('0.6, 0.8 1.0，1.2、2')).toEqual([0.6, 0.8, 1, 1.2, 2])
    expect(parseStrengths('0.6, abc')).toBeNull()
  })

  it('takes one prompt per non-empty line', () => {
    expect(gridPrompts(form.prompt)).toEqual(['一只猫', '一座灯塔'])
  })

  it('accepts a valid grid and builds its body', () => {
    expect(gridProblem(form, false, input, false)).toBeNull()
    expect(gridBody({ ...form, seed: 7, size: 768, steps: 25 }, false, input)).toEqual({
      checkpoints: form.checkpoints, strengths: [0.6, 0.8, 1], prompts: ['一只猫', '一座灯塔'], seed: 7, size: 768, steps: 25,
    })
  })

  it('names what is wrong', () => {
    expect(gridProblem({ ...form, checkpoints: [] }, false, input, false)).toBe('至少勾选一个 checkpoint')
    expect(gridProblem({ ...form, strengths: '1, 1' }, false, input, false)).toBe('强度有重复')
    expect(gridProblem({ ...form, strengths: '2.5' }, false, input, false)).toBe('强度要在 0 到 2 之间')
    expect(gridProblem({ ...form, strengths: '' }, false, input, false)).toBe('强度要写数字,用逗号分开')
    expect(gridProblem({ ...form, strengths: '0.2 0.4 0.6 0.8 1.0 1.2' }, false, input, false)).toBe('强度最多 5 个')
    const many = Array.from({ length: 6 }, (_, i) => `epoch-${i}.safetensors`)
    expect(gridProblem({ ...form, checkpoints: many }, false, input, false)).toBe('checkpoint × 强度最多 16 列')
    expect(gridProblem({ ...form, prompt: 'a\nb\nc\nd\ne' }, false, input, false)).toBe('提示词最多 4 行')
    expect(gridProblem({ ...form, prompt: ' \n' }, false, input, false)).toBe('提示词未填写')
    expect(gridProblem(form, true, input, false)).toBe('先选择样本组或上传输入图')
  })

  it('sends the edit inputs it has', () => {
    const grouped = { ...input, group: '3' }
    expect(gridBody({ ...form, seed: 1, size: 512, steps: 5 }, true, grouped)).toMatchObject({ group: '3' })
    const uploaded = { ...input, token: 'a'.repeat(32) }
    expect(gridBody({ ...form, seed: 1, size: 512, steps: 5 }, true, uploaded)).toMatchObject({ inputs_token: 'a'.repeat(32) })
  })

  it('labels columns and counts images', () => {
    expect(columnLabel({ checkpoint: 'epoch-1.safetensors', strength: 0.8 })).toBe('epoch-1 ×0.8')
    expect(gridSummary(2, 3, 2)).toBe('2 条提示词 × (底模 + 6 列) = 14 张,一个任务')
  })
})
