import type { TestLora } from './api'
import { checkpointLabel } from './samples'

/** One LoRA row of the tester: a checkpoint of a training run, or a file of the LoRA library. */
export type TesterLora = { source: 'run' | 'file'; run: string; checkpoint: string; file: string; strength: number }
/** Images uploaded for an edit test; `run` is the edit training run they were uploaded under. */
export type TesterInputs = { run: string; token: string; files: string[] }
export type TesterForm = {
  name: string; loras: TesterLora[]; prompt: string; seed: number; size: 512 | 768 | 1024; steps: number
  inputs: TesterInputs | null
}

export const MAX_LORAS = 3
export const DEFAULT_TEST_NAME = 'LoRA 测试'

export const emptyLora = (): TesterLora => ({ source: 'run', run: '', checkpoint: '', file: '', strength: 1 })

/** The identity of a row's LoRA, '' while the row has not picked one. */
function loraKey(lora: TesterLora): string {
  if (lora.source === 'file') return lora.file ? `file:${lora.file}` : ''
  return lora.run && lora.checkpoint ? `run:${lora.run}/${lora.checkpoint}` : ''
}

/** Why 生成对比 cannot go, or null when it can. */
export function testProblem(form: Pick<TesterForm, 'loras' | 'prompt'>): string | null {
  const keys = form.loras.map(loraKey)
  if (!keys.length || keys.some(key => !key)) return '至少选择一个 LoRA'
  if (!form.prompt.trim()) return '提示词未填写'
  if (form.loras.some(({ strength }) => !Number.isFinite(strength) || strength < 0 || strength > 2)) return '强度需在 0–2 之间'
  if (new Set(keys).size !== keys.length) return '同一个 LoRA 不能选两次'
  return null
}

/** `POST /tests` body: each LoRA sends only the keys of its chosen source; inputs only when uploaded. */
export function testBody(form: TesterForm) {
  return {
    name: form.name.trim() || DEFAULT_TEST_NAME,
    loras: form.loras.map(lora => lora.source === 'file'
      ? { file: lora.file, strength: lora.strength }
      : { run: lora.run, checkpoint: lora.checkpoint, strength: lora.strength }),
    prompt: form.prompt.trim(), seed: form.seed, size: form.size, steps: form.steps,
    ...(form.inputs ? { inputs_token: form.inputs.token, inputs_run: form.inputs.run } : {}),
  }
}

/** One LoRA of a test run for display: `run name · checkpoint × strength` or `file × strength`. */
export function loraLabel(lora: TestLora, runs: { id: string; name: string }[]): string {
  if (lora.file) return `${lora.file} × ${lora.strength}`
  const name = runs.find(run => run.id === lora.run)?.name ?? `任务 ${(lora.run ?? '').slice(0, 8)}`
  return `${name} · ${checkpointLabel(lora.checkpoint ?? '')} × ${lora.strength}`
}
