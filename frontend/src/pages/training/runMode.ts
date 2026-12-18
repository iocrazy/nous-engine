import type { DatasetMode, Run } from './api'

/**
 * Mode of the training behind a run: its own for a training run; for a preview (which itself always reports
 * `image`) the mode of its source training run, or null when that run is not among `runs`.
 */
export function sourceMode(run: Run, runs: Run[]): DatasetMode | null {
  if (run.kind === 'training') return run.mode
  const source = runs.find(item => item.id === run.source_run)
  return source?.kind === 'training' ? source.mode : null
}

/** Badge text for a run row; null rather than a guess when a preview's source is unknown. */
export function runModeBadge(run: Run, runs: Run[]): string | null {
  if (run.kind === 'samples') return '样图'
  const mode = sourceMode(run, runs)
  return mode === null ? null : mode === 'edit' ? '编辑' : '文生图'
}
