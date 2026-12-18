/** Trainer iterations: one per dataloader batch; gradient accumulation does not reduce it. */
export function estimateSteps(count: number, repeat: number, epochs: number): number {
  return count * repeat * epochs
}

/** Optimizer updates, one per `accumulation` iterations. */
export function optimizerUpdates(steps: number, accumulation: number): number {
  return Math.ceil(steps / accumulation)
}

/** With 每几步保存 > 0 the trainer writes step files (plus a final one); with 0 it writes one per epoch. */
export function checkpointCount(steps: number, saveSteps: number, epochs: number): number {
  return saveSteps > 0 ? Math.ceil(steps / saveSteps) : epochs
}

/**
 * 「预计 N 步 · 将保存 M 个 checkpoint」 (plus 「 · 参数更新 K 次」 when accumulating), or 「预计 — 步」 while a
 * field it depends on is blank or not a valid count — never NaN.
 */
export function stepsSummary({ count, repeat, epochs, saveSteps, accumulation }: {
  count: number; repeat: number; epochs: number; saveSteps: number; accumulation: number
}): string {
  const counts = [count, repeat, epochs, saveSteps, accumulation]
  if (!counts.every(Number.isInteger) || repeat < 1 || epochs < 1 || saveSteps < 0 || accumulation < 1) return '预计 — 步'
  const steps = estimateSteps(count, repeat, epochs)
  const updates = accumulation > 1 ? ` · 参数更新 ${optimizerUpdates(steps, accumulation)} 次` : ''
  return `预计 ${steps} 步 · 将保存 ${checkpointCount(steps, saveSteps, epochs)} 个 checkpoint${updates}`
}
