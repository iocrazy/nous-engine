import { describe, expect, it } from 'vitest'
import { NousApiError } from '../../../api/errors'
import { defaultDedupeChecked, errorDetail, previewNames } from './batch'

describe('previewNames', () => {
  it('numbers in order, zero-pads and keeps the original extension', () => {
    expect(previewNames(['a.jpg', 'b.PNG', 'c'], 'img-', 7, 3)).toEqual(['img-007.jpg', 'img-008.PNG', 'img-009'])
  })
  it('does not treat a leading dot or a trailing dot as an extension', () => {
    expect(previewNames(['.hidden', 'x.'], 'p', 1, 1)).toEqual(['p1', 'p2'])
  })
  it('limits the output to the requested count', () => {
    expect(previewNames(['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg'], 'n', 1, 2, 3)).toEqual(['n01.jpg', 'n02.jpg', 'n03.jpg'])
  })
})

describe('errorDetail', () => {
  it('reads structured detail from an API error body', () => {
    const err = new NousApiError({ detail: { message: '重名', conflicts: ['a.jpg'] } }, 409)
    expect(err.message).toBe('重名')
    expect(errorDetail(err)).toEqual({ message: '重名', conflicts: ['a.jpg'] })
  })
  it('returns an empty object for ordinary errors', () => {
    expect(errorDetail(new Error('x'))).toEqual({})
    expect(errorDetail(new NousApiError({ error: { message: 'm' } }, 400))).toEqual({})
  })
})

describe('defaultDedupeChecked', () => {
  const groups = [['a', 'b', 'c'], ['d', 'e']]
  it('pre-checks all but the first of each group in a plain dataset', () => {
    expect([...defaultDedupeChecked(groups, false)]).toEqual(['b', 'c', 'e'])
  })
  it('pre-checks nothing in an edit dataset (inputs may be shared by groups)', () => {
    expect(defaultDedupeChecked(groups, true).size).toBe(0)
  })
})
