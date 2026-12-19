import type { PreviewInputState } from './previewInput'
import { previewBody } from './previewInput'
import { checkpointLabel } from './samples'
import { testBody, testProblem, type TesterInputs, type TesterLora } from './tester'

/**
 * The 效果预览 form. The main LoRA is checkpoints of one training run (each ticked checkpoint is one comparison) or a
 * library file; `extras` are LoRAs stacked on top of it.
 */
export type CompareForm = {
  source: 'run' | 'file'
  run: string
  checkpoints: string[]
  file: string
  strength: number
  extras: TesterLora[]
  prompt: string
  seed: number
  size: 512 | 768 | 1024
  steps: number
}

export const MAX_EXTRAS = 2

/** One request to send: a checkpoint preview (`/runs/{id}/preview`, publishable) or a LoRA test (`/tests`). */
export type CompareRequest = { path: string; body: object }

type Context = {
  /** The chosen training run's name and whether it trained an edit LoRA. */
  runName: string
  edit: boolean
  /** Edit inputs chosen for the training run (group or upload). */
  input: PreviewInputState
  /** Uploaded inputs for a library LoRA (owned by an edit training run), or null. */
  fileInputs: TesterInputs | null
  uploading: boolean
}

const mainLoras = (form: CompareForm): TesterLora[] => form.source === 'file'
  ? [{ source: 'file', run: '', checkpoint: '', file: form.file, strength: form.strength }]
  : form.checkpoints.map(checkpoint => ({ source: 'run', run: form.run, checkpoint, file: '', strength: form.strength }))

/** Why 生成对比 cannot go, or null when it can. */
export function compareProblem(form: CompareForm, ctx: Context): string | null {
  if (form.source === 'run' && !form.run) return '先选择训练任务'
  if (form.source === 'run' && !form.checkpoints.length) return '至少勾选一个 checkpoint'
  if (form.source === 'file' && !form.file) return '先选择 LoRA 文件'
  for (const lora of mainLoras(form)) {
    const problem = testProblem({ loras: [lora, ...form.extras], prompt: form.prompt })
    if (problem) return problem
  }
  if (ctx.uploading) return '正在上传输入图'
  if (form.source === 'run' && ctx.edit) {
    if (!ctx.input.group && !ctx.input.token) return '先选择样本组或上传输入图'
    if (form.extras.length && !ctx.input.token) return '叠加 LoRA 时只能用上传的输入图'
  }
  return null
}

/**
 * What 生成对比 sends, in order: one request per ticked checkpoint. A lone training checkpoint goes through the
 * checkpoint preview (it can be published and takes a snapshot group); anything stacked or from the library is a test.
 */
export function compareRequests(form: CompareForm, ctx: Context): CompareRequest[] {
  const common = { prompt: form.prompt.trim(), seed: form.seed, size: form.size, steps: form.steps }
  return mainLoras(form).map(lora => {
    if (lora.source === 'run' && !form.extras.length) {
      return {
        path: `/runs/${form.run}/preview`,
        body: previewBody({ checkpoint: lora.checkpoint, strength: form.strength, ...common }, ctx.edit, ctx.input),
      }
    }
    const inputs = lora.source === 'run'
      ? ctx.edit && ctx.input.token ? { run: form.run, token: ctx.input.token, files: ctx.input.files } : null
      : ctx.fileInputs
    const name = lora.source === 'run' ? `${ctx.runName} · ${checkpointLabel(lora.checkpoint)}` : lora.file.split('/').pop() ?? lora.file
    return { path: '/tests', body: testBody({ name, loras: [lora, ...form.extras], ...common, inputs }) }
  })
}
