/**
 * Speed and time left of a training run, from its start time and current step. The start time includes loading the
 * model, so early in a run the speed reads low and the time left high; it settles as steps accumulate.
 */
export type Pace = { perMinute: number | null; remainingMs: number | null; elapsedMs: number | null }

export function runPace(run: { step: number; total_steps: number; started_at: string | null; finished_at: string | null },
  now: number): Pace {
  if (!run.started_at) return { perMinute: null, remainingMs: null, elapsedMs: null }
  const end = run.finished_at ? Date.parse(run.finished_at) : now
  const elapsedMs = Math.max(0, end - Date.parse(run.started_at))
  if (run.step <= 0 || elapsedMs <= 0) return { perMinute: null, remainingMs: null, elapsedMs }
  const perMs = run.step / elapsedMs
  const left = Math.max(0, run.total_steps - run.step)
  return { perMinute: perMs * 60_000, remainingMs: run.finished_at ? 0 : left / perMs, elapsedMs }
}

/** 「2 小时 5 分」「12 分」「40 秒」; '—' for null. */
export function duration(ms: number | null): string {
  if (ms === null) return '—'
  const seconds = Math.round(ms / 1000)
  if (seconds < 60) return `${seconds} 秒`
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `${minutes} 分`
  return `${Math.floor(minutes / 60)} 小时 ${minutes % 60} 分`
}
