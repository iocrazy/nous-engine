import { describe, expect, it } from 'vitest'
import { stepId } from './useStepKeys'

describe('stepId', () => {
  const ids = ['a', 'b', 'c']
  it('moves by the step and stops at both ends', () => {
    expect(stepId(ids, 'b', 1)).toBe('c')
    expect(stepId(ids, 'c', 1)).toBe('c')
    expect(stepId(ids, 'a', -1)).toBe('a')
  })
  it('falls back to the first item when the current one is not listed', () => {
    expect(stepId(ids, 'x', 1)).toBe('a')
    expect(stepId([], 'x', 1)).toBe('')
  })
})
