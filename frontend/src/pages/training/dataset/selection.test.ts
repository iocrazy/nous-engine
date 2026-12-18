import { describe, expect, it } from 'vitest'
import type { Sample } from '../api'
import {
  invertSelection, naturalCompare, orderPickedForLaunch, removePicked, replaceVisiblePicked, selectInterval,
  sortSamples,
} from './selection'

const sample = (id: string, name: string, position: number, created_at = '2026-12-17T00:00:00+00:00'): Sample => ({
  id, name, caption: '', width: 1, height: 1, folder_id: null, position, size: null, caption_error: null, created_at,
  slot: null, group_key: null, stem: name,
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
    expect(sortSamples(list, 'imported').map(s => s.id)).toEqual(['1', '3', '2'])  // same created_at → position
    expect(list.map(s => s.id)).toEqual(['1', '2', '3'])
  })

  it('replaces picked among visible ids and leaves non-visible picked ids untouched', () => {
    // x, y are picked but not visible; a stays visible+picked, b is dropped, c is added.
    expect(replaceVisiblePicked(['x', 'a', 'b', 'y'], ['a', 'b', 'c'], ['a', 'c'])).toEqual(['x', 'y', 'a', 'c'])
    expect(replaceVisiblePicked(['x', 'a'], ['a', 'b'], [])).toEqual(['x'])
  })

  it('replaces visible picks in display order, not in the order they were passed', () => {
    expect(replaceVisiblePicked([], ['a', 'b', 'c'], ['c', 'a'])).toEqual(['a', 'c'])
  })

  it('orders the picked ids for launch by display order and drops ids that no longer exist', () => {
    expect(orderPickedForLaunch(['a', 'b', 'c', 'd'], ['d', 'gone', 'a'])).toEqual(['a', 'd'])
    expect(orderPickedForLaunch(['a', 'b'], [])).toEqual([])
  })

  it('sorts by import time, which differs from manual order after a reorder', () => {
    // Imported a, b, c in that order, then manually reordered to c, a, b.
    const list = [
      sample('a', 'a.jpg', 1, '2026-12-17T01:00:00+00:00'),
      sample('b', 'b.jpg', 2, '2026-12-17T02:00:00+00:00'),
      sample('c', 'c.jpg', 0, '2026-12-17T03:00:00+00:00'),
    ]
    expect(sortSamples(list, 'manual').map(s => s.id)).toEqual(['c', 'a', 'b'])
    expect(sortSamples(list, 'imported').map(s => s.id)).toEqual(['a', 'b', 'c'])
  })

  it('removes deleted ids from the picked list and keeps the rest in order', () => {
    expect(removePicked(['c', 'a', 'b', 'x'], ['a', 'x'])).toEqual(['c', 'b'])
    expect(removePicked(['a'], [])).toEqual(['a'])
  })
})
