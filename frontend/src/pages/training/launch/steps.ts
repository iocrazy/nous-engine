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
