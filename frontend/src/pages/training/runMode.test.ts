import { describe, expect, it } from 'vitest'
import type { Run } from './api'
import { runModeBadge, sourceMode } from './runMode'

function run(id: string, extra: Partial<Run> = {}): Run {
  return {
    id, name: id, status: 'completed', total_steps: 1, error: null, started_at: null, finished_at: null,
    kind: 'training', checkpoint: null, prompt: null, seed: null, published: null, source_run: null,
    mode: 'image', groups: [], rank: null, resume: null, samples_run: null, ...extra,
  }
}

describe('sourceMode', () => {
  const runs = [run('t1', { mode: 'edit', groups: ['1'] }), run('t2'), run('p1', { kind: 'preview', source_run: 't1' })]

  it('is the run’s own mode for a training run', () => {
    expect(sourceMode(runs[0], runs)).toBe('edit')
    expect(sourceMode(runs[1], runs)).toBe('image')
  })

  it('is the source training run’s mode for a preview (which itself reports image)', () => {
    expect(sourceMode(runs[2], runs)).toBe('edit')
    expect(sourceMode(run('p2', { kind: 'preview', source_run: 't2' }), runs)).toBe('image')
  })

  it('is unknown when the source run is not loaded', () => {
    expect(sourceMode(run('p3', { kind: 'preview', source_run: 'gone' }), runs)).toBeNull()
    expect(sourceMode(run('p4', { kind: 'preview' }), runs)).toBeNull()
  })
})

describe('runModeBadge', () => {
  it('labels known modes and leaves unknown preview sources unlabelled', () => {
    const runs = [run('t1', { mode: 'edit' })]
    expect(runModeBadge(runs[0], runs)).toBe('编辑')
    expect(runModeBadge(run('t2'), runs)).toBe('文生图')
    expect(runModeBadge(run('p1', { kind: 'preview', source_run: 't1' }), runs)).toBe('编辑')
    expect(runModeBadge(run('p2', { kind: 'preview', source_run: 'gone' }), runs)).toBeNull()
  })
})

describe('runModeBadge for sample runs', () => {
  it('marks a samples run 样图', () => {
    expect(runModeBadge(run('s1', { kind: 'samples', source_run: 't1' }), [])).toBe('样图')
  })
})
