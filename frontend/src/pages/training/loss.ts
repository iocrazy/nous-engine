export type LossPoint = { step: number; loss: number }
export type SmoothedPoint = LossPoint & { smoothed: number }

/** Defaults the loss chart assumes for runs whose spec predates a key (the server's own defaults). */
const LR_DEFAULTS = { lr: 1e-4, warmUp: 5, accumulation: 1 }

/** The learning-rate settings of a run spec (`GET /runs/{id}/config`); a missing or odd key takes its default. */
export function lrSettings(spec: Record<string, unknown> | undefined) {
  const pick = (key: string, fallback: number) => {
    const value = spec?.[key]
    return typeof value === 'number' && Number.isFinite(value) ? value : fallback
  }
  return {
    lr: pick('learning_rate', LR_DEFAULTS.lr), warmUp: pick('warm_up_steps', LR_DEFAULTS.warmUp),
    accumulation: pick('gradient_accumulation_steps', LR_DEFAULTS.accumulation),
  }
}

/**
 * Exponential moving average of the loss, `factor` clamped to 0–0.99; 0 leaves every value as it is. The average
 * starts at 0 and is divided by `1 − factorⁿ` (bias correction), so the first points are not pulled towards 0.
 */
export function smooth(points: LossPoint[], factor: number): SmoothedPoint[] {
  const weight = Math.min(0.99, Math.max(0, Number.isFinite(factor) ? factor : 0))
  let last = 0
  return points.map((point, index) => {
    last = last * weight + (1 - weight) * point.loss
    const debias = 1 - weight ** (index + 1)
    return { ...point, smoothed: weight === 0 ? point.loss : last / debias }
  })
}

/**
 * Learning rate at a logged step (from 1): the trainer warms up linearly per parameter update, then stays at `lr`.
 * With gradient accumulation a step belongs to update `floor((step − 1) / accumulation)` (from 0).
 */
export function learningRate(step: number, lr: number, warmUp: number, accumulation: number): number {
  const update = Math.floor((step - 1) / Math.max(1, accumulation))
  return lr * Math.min(1, (update + 1) / Math.max(1, warmUp))
}
