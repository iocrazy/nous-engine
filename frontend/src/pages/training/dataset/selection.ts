import type { Sample } from '../api'

export type SortMode = 'manual' | 'name' | 'imported'

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })

export function naturalCompare(a: string, b: string): number {
  return collator.compare(a, b)
}

/**
 * `manual` follows `position`; `imported` is `created_at` ascending (ties by `position`);
 * `name` is natural order on the display name.
 */
export function sortSamples(samples: Sample[], mode: SortMode): Sample[] {
  const copy = [...samples]
  if (mode === 'name') return copy.sort((a, b) => naturalCompare(a.name, b.name) || a.position - b.position)
  if (mode === 'imported') {
    return copy.sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at) || a.position - b.position)
  }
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

/**
 * New picked list after a selection tool acted on the visible ids: picked ids outside `visibleIds`
 * stay exactly as they were, the visible part becomes `next` (kept in display order).
 */
export function replaceVisiblePicked(current: string[], visibleIds: string[], next: string[]): string[] {
  const keep = new Set(next)
  const shown = new Set(visibleIds)
  return [...current.filter(id => !shown.has(id)), ...visibleIds.filter(id => keep.has(id))]
}

/** Picked ids in the dataset's display order (`displayIds`), ignoring picked ids that no longer exist. */
export function orderPickedForLaunch(displayIds: string[], picked: string[]): string[] {
  const keep = new Set(picked)
  return displayIds.filter(id => keep.has(id))
}

/** `current` without the `removed` ids, order kept (after a batch delete). */
export function removePicked(current: string[], removed: string[]): string[] {
  const gone = new Set(removed)
  return current.filter(id => !gone.has(id))
}
