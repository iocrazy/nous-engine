import { describe, expect, it } from 'vitest'
import type { Sample } from '../api'
import { invertSelection, naturalCompare, selectInterval, sortSamples } from './selection'

const sample = (id: string, name: string, position: number): Sample => ({
  id, name, caption: '', width: 1, height: 1, folder_id: null, position, size: null, caption_error: null,
})

describe('selection', () => {
  it('sorts names naturally', () => {
    expect(['10.jpg', '2.jpg', '1.jpg'].sort(naturalCompare)).toEqual(['1.jpg', '2.jpg', '10.jpg'])
  })

  it('selects every step-th item from a 1-based start', () => {
    expect(selectInterval(['a', 'b', 'c', 'd', 'e'], 1, 2)).toEqual(['a', 'c', 'e'])
    expect(selectInterval(['a', 'b', 'c', 'd', 'e'], 2, 2)).toEqual(['b', 'd'])
    expect(selectInterval(['a', 'b'], 5, 1)).toEqual([])
  })

  it('treats a bad start or step as the smallest legal value', () => {
    expect(selectInterval(['a', 'b', 'c'], 0, 0)).toEqual(['a', 'b', 'c'])
    expect(selectInterval(['a', 'b', 'c'], Number.NaN, 2)).toEqual(['a', 'c'])
  })

  it('inverts within the given ids', () => {
    expect(invertSelection(['a', 'b', 'c'], ['b'])).toEqual(['a', 'c'])
    expect(invertSelection(['a', 'b'], ['x'])).toEqual(['a', 'b'])
  })

  it('sorts by name or by position without mutating the input', () => {
    const list = [sample('1', '10.jpg', 0), sample('2', '2.jpg', 2), sample('3', '1.jpg', 1)]
    expect(sortSamples(list, 'name').map(s => s.id)).toEqual(['3', '2', '1'])
    expect(sortSamples(list, 'manual').map(s => s.id)).toEqual(['1', '3', '2'])
    expect(sortSamples(list, 'imported').map(s => s.id)).toEqual(['1', '3', '2'])
    expect(list.map(s => s.id)).toEqual(['1', '2', '3'])
  })
})
