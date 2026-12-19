/** Moves the run at `index` one place up (-1) or down (+1); out of range leaves the order as it is. */
export function moved(order: string[], index: number, step: -1 | 1): string[] {
  const target = index + step
  if (target < 0 || target >= order.length) return order
  const next = [...order]
  ;[next[index], next[target]] = [next[target], next[index]]
  return next
}
