import type { Sample } from '../api'

export type SortMode = 'manual' | 'name' | 'imported'

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })

export function naturalCompare(a: string, b: string): number {
  return collator.compare(a, b)
}

/** `manual` and `imported` both follow `position`; `name` is natural order on the display name. */
export function sortSamples(samples: Sample[], mode: SortMode): Sample[] {
  const copy = [...samples]
  if (mode === 'name') return copy.sort((a, b) => naturalCompare(a.name, b.name) || a.position - b.position)
  return copy.sort((a, b) => a.position - b.position)
}

/** `start` is 1-based; every `step`-th id from there on. Bad numbers fall back to 1. */
export function selectInterval(ids: string[], start: number, step: number): string[] {
  const first = Number.isFinite(start) && start >= 1 ? Math.floor(start) : 1
  const every = Number.isFinite(step) && step >= 1 ? Math.floor(step) : 1
  return ids.filter((_, index) => index + 1 >= first && (index + 1 - first) % every === 0)
}

/** Of `ids`, the ones not currently picked, in `ids` order. */
export function invertSelection(ids: string[], picked: string[]): string[] {
  const set = new Set(picked)
  return ids.filter(id => !set.has(id))
}
