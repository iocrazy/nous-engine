import type { PreviewInputState } from './previewInput'
import { checkpointLabel } from './samples'

/** 网格对比 limits, the same as the backend's: up to 8 checkpoints, 5 strengths, 4 prompts and 16 columns. */
export const GRID_MAX = { checkpoints: 8, strengths: 5, prompts: 4, columns: 16 } as const
export const DEFAULT_STRENGTHS = '0.6, 0.8, 1.0'

/** The strengths field (`0.6, 0.8 1.0`) as numbers; null when any entry is not a number. */
export function parseStrengths(text: string): number[] | null {
  const parts = text.split(/[\s,，、]+/).filter(Boolean)
  const values = parts.map(Number)
  return values.some(value => Number.isNaN(value)) ? null : values
}

/** The prompt field as grid rows: one prompt per non-empty line. */
export function gridPrompts(text: string): string[] {
  return text.split('\n').map(line => line.trim()).filter(Boolean)
}

type Grid = { run: string; checkpoints: string[]; strengths: string; prompt: string }

/** Why the grid cannot be generated, or null when it can. */
export function gridProblem(form: Grid, edit: boolean, input: PreviewInputState, uploading: boolean): string | null {
  if (!form.run) return '先选择训练任务'
  if (!form.checkpoints.length) return '至少勾选一个 checkpoint'
  if (form.checkpoints.length > GRID_MAX.checkpoints) return `最多勾选 ${GRID_MAX.checkpoints} 个 checkpoint`
  const strengths = parseStrengths(form.strengths)
  if (!strengths?.length) return '强度要写数字,用逗号分开'
  if (strengths.length > GRID_MAX.strengths) return `强度最多 ${GRID_MAX.strengths} 个`
  if (strengths.some(value => value < 0 || value > 2)) return '强度要在 0 到 2 之间'
  if (new Set(strengths).size !== strengths.length) return '强度有重复'
  if (form.checkpoints.length * strengths.length > GRID_MAX.columns) return `checkpoint × 强度最多 ${GRID_MAX.columns} 列`
  const prompts = gridPrompts(form.prompt)
  if (!prompts.length) return '提示词未填写'
  if (prompts.length > GRID_MAX.prompts) return `提示词最多 ${GRID_MAX.prompts} 行`
  if (prompts.some(prompt => prompt.length > 2000)) return '每行提示词最多 2000 字'
  if (uploading) return '正在上传输入图'
  if (edit && !input.group && !input.token) return '先选择样本组或上传输入图'
  return null
}

/** The body of `POST /runs/{run}/grid`; call only when `gridProblem` is null. */
export function gridBody(form: Grid & { seed: number; size: number; steps: number }, edit: boolean, input: PreviewInputState) {
  return {
    checkpoints: form.checkpoints, strengths: parseStrengths(form.strengths), prompts: gridPrompts(form.prompt),
    seed: form.seed, size: form.size, steps: form.steps,
    ...(edit ? input.group ? { group: input.group } : { inputs_token: input.token } : {}),
  }
}

/** A grid column header: `epoch-1 ×0.8`. */
export function columnLabel(column: { checkpoint: string; strength: number }): string {
  return `${checkpointLabel(column.checkpoint)} ×${column.strength}`
}

/** One sentence for the bar: how many images the grid renders. */
export function gridSummary(checkpoints: number, strengths: number, prompts: number): string {
  const columns = checkpoints * strengths
  return `${prompts} 条提示词 × (底模 + ${columns} 列) = ${prompts * (columns + 1)} 张,一个任务`
}
