import { RUN_STATUS } from './api'

/** A grid cell the user opened for comparison: the sample run's base image and one checkpoint's image. */
export type SamplePair = {
  /** The samples run that owns the images. */
  samplesRun: string
  /** The training run the checkpoint belongs to (the run the 效果预览 tab shows). */
  source: string
  checkpoint: string
  index: number
  prompt: string
}

/** Checkpoint column header: `step-500.safetensors` -> `step-500`. */
export function checkpointLabel(checkpoint: string): string {
  return checkpoint.replace(/\.safetensors$/, '')
}

/** Image file name of a grid cell; `null` checkpoint is the base-model column. */
export function sampleName(checkpoint: string | null, index: number): string {
  return `${checkpoint === null ? 'base' : checkpointLabel(checkpoint)}-p${index}.png`
}

/** The backend prefixes a training error with this when training succeeded but the sample run could not be queued. */
export const TRAINING_DONE_NOTICE = '训练已完成;'

export function isNotice(error: string | null): boolean {
  return Boolean(error?.startsWith(TRAINING_DONE_NOTICE))
}

type SamplesProgress = { status: string; step: number; total_steps: number; error: string | null }

/** One line for the 自动样图 block: 排队 / 生成中 a/b / 完成 / 失败原因. */
export function samplesStatus(run: SamplesProgress): string {
  if (run.status === 'running' || run.status === 'preparing') return `生成中 ${run.step}/${run.total_steps}`
  if (run.status === 'failed') return run.error ? `失败:${run.error}` : '失败'
  return RUN_STATUS[run.status] ?? run.status
}

/**
 * Position of a grid cell in the order the samples run writes images: every prompt's base image first
 * (prompt 0..n-1), then checkpoint by checkpoint, prompts in order. `null` checkpoint is the base column.
 */
export function cellIndex(checkpoint: number | null, prompt: number, promptCount: number): number {
  return (checkpoint === null ? 0 : (checkpoint + 1) * promptCount) + prompt
}

/** Whether a cell's image can exist yet: all of a completed run, else only those written so far (`step`). */
export function cellReady(run: { status: string; step: number }, index: number): boolean {
  return run.status === 'completed' || index < run.step
}

/**
 * 训练中样图 checkpoint columns: the run's `live_samples.stems` without `base`, named like checkpoint files
 * (`step-500.safetensors`). A resumed run has no `base` stem at all (its starting model is already a LoRA).
 */
export function liveCheckpoints(stems: string[]): string[] {
  return stems.filter(stem => stem !== 'base').map(stem => `${stem}.safetensors`)
}

/**
 * Position of a 训练中样图 cell in the order the training process writes them: column by column in `stems` order,
 * prompts in order. `null` checkpoint is the base column (only present when `stems` has `base`).
 */
export function liveCellIndex(stems: string[], checkpoint: string | null, prompt: number, promptCount: number): number {
  return stems.indexOf(checkpoint === null ? 'base' : checkpointLabel(checkpoint)) * promptCount + prompt
}

/**
 * How far (by `cellIndex`) the training run has written its live samples. Images are written strictly in order and
 * `done` counts the files that exist, so every gap below the frontier (a cell whose image failed to load — a render
 * that failed for good) pushes it one further.
 */
export function liveFrontier(done: number, failed: number[]): number {
  let frontier = done
  for (const index of [...failed].sort((a, b) => a - b)) if (index < frontier) frontier++
  return frontier
}

export type LiveCell = 'image' | 'pending' | 'missing'

/**
 * One 训练中样图 cell: `image` = request it, `pending` = the loading placeholder, `missing` = 未生成.
 * `failedAt` is the `done` count at which its image failed to load (absent when it has not failed); `maxLoaded` the
 * highest cell index whose image loaded (-1 for none); `finished` = the run is no longer active.
 */
export function liveCellState(index: number, { done, finished, frontier, maxLoaded, failedAt }: {
  done: number; finished: boolean; frontier: number; maxLoaded: number; failedAt?: number
}): LiveCell {
  if (failedAt !== undefined) {
    if (maxLoaded > index) return 'missing' // a later image exists: this render failed and never comes back
    if (failedAt === done) return finished ? 'missing' : 'pending'
  }
  return finished || index < frontier ? 'image' : 'pending'
}
