import type { DatasetMode, Run } from './api'

/**
 * Mode of the training behind a run (null for a test run): its own for a training run; for a preview (which itself always reports
 * `image`) the mode of its source training run, or null when that run is not among `runs`.
 */
export function sourceMode(run: Run, runs: Run[]): DatasetMode | null {
  if (run.kind === 'training') return run.mode
  // A test run belongs to no training; a retried one's source_run is the earlier test run, not a training.
  if (run.kind === 'test') return null
  const source = runs.find(item => item.id === run.source_run)
  return source?.kind === 'training' ? source.mode : null
}

/** Badge text for a run row; null rather than a guess when a preview's source is unknown. */
export function runModeBadge(run: Run, runs: Run[]): string | null {
  if (run.kind === 'samples') return '样图'
  if (run.kind === 'test') return 'LoRA 测试'
  const mode = sourceMode(run, runs)
  return mode === null ? null : mode === 'edit' ? '编辑' : '文生图'
}

/** The newest training run, else the newest job: what the runs page opens on. */
export function defaultJob(runs: Run[]): string {
  return (runs.find(run => run.kind === 'training') ?? runs[0])?.id ?? ''
}
