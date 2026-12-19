import { useEffect, useRef } from 'react'

/**
 * ← / → step through items and ⌘S / Ctrl+S saves, while `enabled`. Arrows are left alone while typing in a field;
 * the save shortcut works from anywhere (that is where it is needed: the caption box).
 */
export function useStepKeys(enabled: boolean, handlers: { prev: () => void; next: () => void; save: () => void }) {
  const ref = useRef(handlers)
  useEffect(() => { ref.current = handlers })
  useEffect(() => {
    if (!enabled) return
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 's') {
        event.preventDefault()
        ref.current.save()
        return
      }
      const target = event.target as HTMLElement | null
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) return
      if (event.key === 'ArrowLeft') { event.preventDefault(); ref.current.prev() }
      if (event.key === 'ArrowRight') { event.preventDefault(); ref.current.next() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [enabled])
}

/** The item `by` steps from `current` in `ids`, clamped to the ends; the first item when `current` is not listed. */
export function stepId(ids: string[], current: string, by: number): string {
  const index = ids.indexOf(current)
  if (index < 0) return ids[0] ?? ''
  return ids[Math.min(ids.length - 1, Math.max(0, index + by))]
}
