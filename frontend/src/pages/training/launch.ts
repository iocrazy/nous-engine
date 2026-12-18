import { errorDetail } from './dataset/batch'
import { MISSING_CAPTION, type GroupRow } from './dataset/groups'

export type LaunchParams = {
  epochs: number; repeat: number; rank: number; learning_rate: number; max_pixels: number; save_steps: number
}
export type GroupIssue = { key: string; problems: string[] }

export const MIN_FREE_GIB = 40
export const CHECKPOINT_FILE = /^(?:step|epoch)-[0-9]+\.safetensors$/

/** 高级参数 beyond the basic ones. `fixed` picks 固定 over 动态 resolution; null = the field is blank. */
export type AdvancedState = {
  gradient_accumulation_steps: number
  fixed: boolean; height: number | null; width: number | null; min_pixels: number | null
  warm_up_steps: number; weight_decay: number
  gradient_checkpointing_offload: boolean
  optimizer: Optimizer; dataset_num_workers: number
  /** 只保留最近 N 个 checkpoint; null = keep all (not sent). */
  keep_checkpoints: number | null
  /** 触发词 (shown in the basic section); blank = none (not sent). */
  trigger: string
}
export type Optimizer = 'adamw' | 'adam' | 'sgd'
export const OPTIMIZERS: { value: Optimizer; label: string }[] = [
  { value: 'adamw', label: 'AdamW' }, { value: 'adam', label: 'Adam' }, { value: 'sgd', label: 'SGD' },
]
export const ADVANCED_DEFAULTS: AdvancedState = {
  gradient_accumulation_steps: 1, fixed: false, height: null, width: null, min_pixels: null,
  warm_up_steps: 5, weight_decay: 0.01, gradient_checkpointing_offload: false,
  optimizer: 'adamw', dataset_num_workers: 0, keep_checkpoints: null, trigger: '',
}
export const TRIGGER_MAX = 100
export type ResumeChoice = { run: string; checkpoint: string; rank: number } | null
/** `during`: the training process renders after each checkpoint it saves; `after`: a samples run once training ends. */
export type SampleWhen = 'during' | 'after'
export type SampleState = {
  enabled: boolean; prompts: string[]; seed: number; size: number; steps: number; group: string; when: SampleWhen
}
export const SAMPLE_DEFAULTS: SampleState = {
  enabled: false, prompts: [''], seed: 42, size: 768, steps: 25, group: '', when: 'after',
}

/** The group an edit dataset's auto samples take their inputs from: the choice if still picked, else the first. */
export function sampleGroup(state: SampleState, picked: string[]): string {
  return picked.includes(state.group) ? state.group : picked[0] ?? ''
}

type NumberField = {
  key: keyof LaunchParams | 'gradient_accumulation_steps' | 'warm_up_steps' | 'weight_decay' | 'dataset_num_workers'
  label: string; min: number; max: number; integer: boolean
  /** The server wants a value strictly above `min` (学习率 > 0). */
  aboveMin?: boolean
}
/** Every number 开始训练 sends, with the server's range; most of them live in the folded 高级参数. */
export const NUMBER_FIELDS: NumberField[] = [
  { key: 'epochs', label: '训练轮数', min: 1, max: 100, integer: true },
  { key: 'repeat', label: '数据重复次数', min: 1, max: 100, integer: true },
  { key: 'rank', label: 'LoRA Rank', min: 1, max: 128, integer: true },
  { key: 'learning_rate', label: '学习率', min: 0, max: 0.01, integer: false, aboveMin: true },
  { key: 'save_steps', label: '每几步保存', min: 0, max: 10000, integer: true },
  { key: 'max_pixels', label: '最大像素数', min: 65536, max: 4194304, integer: true },
  { key: 'gradient_accumulation_steps', label: '梯度累积', min: 1, max: 16, integer: true },
  { key: 'warm_up_steps', label: '预热步数', min: 0, max: 1000, integer: true },
  { key: 'weight_decay', label: '权重衰减', min: 0, max: 0.1, integer: false },
  { key: 'dataset_num_workers', label: '数据加载线程数', min: 0, max: 8, integer: true },
]

/** The first number field that is blank or outside what the server takes, named; '' when all can be sent. */
export function numbersProblem(params: LaunchParams, advanced: AdvancedState): string {
  const values: Record<NumberField['key'], number> = { ...advanced, ...params }
  for (const { key, label, min, max, integer, aboveMin } of NUMBER_FIELDS) {
    const value = values[key]
    if (!Number.isFinite(value)) return `${label}未填写`
    if (integer && !Number.isInteger(value)) return `${label}须为整数`
    if (aboveMin ? value <= min || value > max : value < min || value > max) {
      return aboveMin ? `${label}须大于 ${min} 且不超过 ${max}` : `${label}须在 ${min}–${max} 之间`
    }
  }
  return ''
}

/** Why the fixed resolution cannot be sent, '' when it can (or the resolution is dynamic). */
export function resolutionProblem(advanced: AdvancedState, maxPixels: number): string {
  if (advanced.fixed) {
    const { height, width } = advanced
    if (height === null || width === null || !Number.isFinite(height) || !Number.isFinite(width)) {
      return '固定分辨率需要同时填写宽和高'
    }
    if (!Number.isInteger(height) || !Number.isInteger(width) || height % 32 || width % 32) {
      return '固定分辨率的宽和高必须是 32 的倍数'
    }
    if (height < 256 || height > 2048 || width < 256 || width > 2048) return '固定分辨率的宽和高须在 256–2048 之间'
    return ''
  }
  const minPixels = advanced.min_pixels
  if (minPixels === null) return ''
  if (!Number.isInteger(minPixels) || minPixels < 65536) return '最小像素数须为不小于 65536 的整数'
  if (minPixels > maxPixels) return '最小像素数不能大于最大像素数'
  return ''
}

/** Why the trigger word or the checkpoint retention cannot be sent (same rules as the server), '' when they can. */
export function optionsProblem(advanced: AdvancedState): string {
  const keep = advanced.keep_checkpoints
  if (keep !== null && (!Number.isInteger(keep) || keep < 1 || keep > 100)) return '保留的 checkpoint 数须为 1–100 的整数'
  const trigger = advanced.trigger.trim()
  if (trigger.length > TRIGGER_MAX) return `触发词最多 ${TRIGGER_MAX} 个字符`
  // eslint-disable-next-line no-control-regex
  if (/[\u0000-\u001f\u007f]/.test(trigger)) return '触发词不能包含换行或控制字符'
  return ''
}

/** Why the sample settings cannot be sent, '' when they can (or auto samples are off). */
export function sampleProblem(state: SampleState): string {
  if (!state.enabled) return ''
  if (!state.prompts.length || state.prompts.some(prompt => !prompt.trim())) return '样图提示词不能为空'
  if (!Number.isInteger(state.seed) || state.seed < 0) return '样图种子需要是非负整数'
  if (!Number.isInteger(state.steps) || state.steps < 5 || state.steps > 50) return '样图步数需在 5–50 之间'
  return ''
}

/** Everything beyond name and selection that 开始训练 needs, as the first reason it cannot go. */
export function paramsProblem(params: LaunchParams, advanced: AdvancedState,
  resume: { run: string; checkpoint: string } | null, samples: SampleState): string {
  return numbersProblem(params, advanced) || resolutionProblem(advanced, params.max_pixels) || optionsProblem(advanced)
    || (resume && !resume.checkpoint ? '选择续训的 checkpoint' : '') || sampleProblem(samples)
}

/**
 * `POST /runs` body: plain datasets send sample ids, edit datasets group keys (never both). Fixed resolution
 * sends height and width (never min_pixels); dynamic sends neither of the two. A blank trigger word and an unset
 * checkpoint retention are left out.
 */
export function runBody(edit: boolean, params: LaunchParams, name: string, datasetId: string, picked: string[],
  allowBlank: boolean, advanced: AdvancedState = ADVANCED_DEFAULTS, resume: ResumeChoice = null,
  samples: SampleState = SAMPLE_DEFAULTS) {
  const { fixed, height, width, min_pixels: minPixels, keep_checkpoints: keep, trigger, ...rest } = advanced
  const resolution = fixed ? { height, width } : minPixels === null ? {} : { min_pixels: minPixels }
  return {
    ...params, ...rest, ...resolution,
    ...(trigger.trim() ? { trigger: trigger.trim() } : {}), ...(keep === null ? {} : { keep_checkpoints: keep }),
    ...(resume ? { resume_run: resume.run, resume_checkpoint: resume.checkpoint } : {}),
    ...(samples.enabled ? { auto_samples: {
      prompts: samples.prompts.map(prompt => prompt.trim()), seed: samples.seed, size: samples.size,
      steps: samples.steps, when: samples.when, ...(edit ? { group: sampleGroup(samples, picked) } : {}),
    } } : {}),
    name, dataset_id: datasetId, ...(edit ? { group_keys: picked } : { sample_ids: picked }), allow_blank: allowBlank,
  }
}

/**
 * Picked groups (picked order) the server would refuse with this 允许空描述 choice — same rule as
 * `training_groups.trainable`; a key the dataset no longer has gets the server's「样本组不存在」.
 */
export function launchBlocked(rows: GroupRow[], keys: string[], allowBlank: boolean): GroupIssue[] {
  const byKey = new Map(rows.map(row => [row.key, row]))
  const blocked: GroupIssue[] = []
  for (const key of keys) {
    const row = byKey.get(key)
    const problems = row
      ? row.problems.filter(problem => !(allowBlank && problem === MISSING_CAPTION))
      : ['样本组不存在']
    if (problems.length) blocked.push({ key, problems })
  }
  return blocked
}

/** Why 开始训练 is disabled, or '' when it is not. */
export function launchDisabledReason({ canQueue, loading, count, name, edit, blocked, problem = '' }: {
  /** A dataset is selected but its detail (mode, groups) has not arrived yet. */
  canQueue: boolean; loading: boolean; count: number; name: string; edit: boolean; blocked: GroupIssue[]
  /** `paramsProblem`: a launch setting the server would refuse. */
  problem?: string
}): string {
  if (!canQueue) return '训练环境未就绪，见上方检查'
  if (loading) return '数据集加载中'
  if (!count) return edit ? '先在数据集页选择组' : '先在数据集页选择素材'
  if (!name.trim()) return '填写任务名称'
  if (problem) return problem
  if (!blocked.length) return ''
  return blocked.every(item => item.problems.every(problem => problem === MISSING_CAPTION))
    ? `${blocked.length} 组缺少描述：勾选「允许空描述」或先补描述`
    : `${blocked.length} 组不能训练，见下方标记`
}

/** The per-group reasons of a 422 `untrainable_groups` answer; [] for any other error. */
export function rejectedGroups(error: unknown): GroupIssue[] {
  const groups = errorDetail(error).groups
  return Array.isArray(groups) ? groups : []
}
