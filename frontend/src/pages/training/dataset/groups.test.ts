import { describe, expect, it } from 'vitest'
import type { Group, Sample } from '../api'
import {
  blockedSummary, deriveKey, emptiedKeys, groupRows, keysOfSamples, outputsOf, samplesOf, slotForFolder, slotsUpdate, splitTrainable,
} from './groups'

function sample(id: string, stem: string, slot: number, extra: Partial<Sample> = {}): Sample {
  return {
    id, name: stem + '.png', stem, slot, group_key: null, caption: '', width: 64, height: 64, folder_id: null,
    position: 0, size: 1, caption_error: null, created_at: '2026-12-17T00:00:00Z', ...extra,
  }
}

describe('slotForFolder', () => {
  it('maps output, input_<n> and slot names', () => {
    expect(slotForFolder('output', ['人物', '背景'])).toBe(0)
    expect(slotForFolder('input_2', ['人物', '背景'])).toBe(2)
    expect(slotForFolder('背景', ['人物', '背景'])).toBe(2)
    expect(slotForFolder('misc', ['人物'])).toBeNull()
  })

  it('accepts 输出, ignores case of the fixed names, rejects inputs beyond the slot count', () => {
    expect(slotForFolder('输出', ['人物'])).toBe(0)
    expect(slotForFolder('Output', ['人物'])).toBe(0)
    expect(slotForFolder('INPUT_1', ['人物'])).toBe(1)
    expect(slotForFolder('input_2', ['人物'])).toBeNull()
    expect(slotForFolder('input_0', ['人物'])).toBeNull()
  })
})

describe('deriveKey', () => {
  it('matches the server vectors (training_groups.derive_key)', () => {
    expect(['1_end', '1_start_1', '7', 'a_b_c'].map(deriveKey)).toEqual(['1', '1', '7', 'a'])
    expect(['_a', '_'].map(deriveKey)).toEqual(['_a', '_'])
  })
})

describe('groupRows', () => {
  const a = sample('a', '1_end', 0, { position: 0 })
  const b = sample('b', '1_start_1', 1, { position: 1 })
  const c = sample('c', '1_start_1b', 1, { position: 2 })
  const d = sample('d', '10_end', 0, { position: 3 })
  const e = sample('e', 'x_in', 1, { position: 4, group_key: '2' })
  const groups: Group[] = [
    { key: '1', output: a, inputs: [b], problems: ['输入 1 多于一张'] },
    { key: '10', output: d, inputs: [null], problems: ['输入 1 缺少'] },
    { key: '2', output: null, inputs: [e], problems: ['缺少输出'] },
  ]

  it('puts every sample of a group into its slot cell, including the second one of a slot', () => {
    const rows = groupRows(groups, [a, b, c, d, e], 1)
    expect(rows.find(row => row.key === '1')!.cells.map(cell => cell.map(s => s.id))).toEqual([['a'], ['b', 'c']])
  })

  it('uses the manual group key over the derived one and sorts keys naturally', () => {
    const rows = groupRows(groups, [a, b, c, d, e], 1)
    expect(rows.map(row => row.key)).toEqual(['1', '2', '10'])
    expect(rows[1].cells.map(cell => cell.map(s => s.id))).toEqual([[], ['e']])
    expect(rows[1].problems).toEqual(['缺少输出'])
  })

  it('takes the whole stem as key when it has no underscore', () => {
    const f = sample('f', '7', 0)
    const g = sample('g', '7_in', 1)
    const rows = groupRows([{ key: '7', output: f, inputs: [g], problems: [] }], [f, g], 1)
    expect(rows[0].cells.map(cell => cell.map(s => s.id))).toEqual([['f'], ['g']])
  })
})

describe('selection helpers', () => {
  const o1 = sample('o1', '1_end', 0)
  const i1 = sample('i1', '1_in', 1)
  const o2 = sample('o2', '2_end', 0)
  const i3 = sample('i3', '3_in', 1)
  const rows = groupRows([
    { key: '1', output: o1, inputs: [i1], problems: ['缺少描述'] },
    { key: '2', output: o2, inputs: [null], problems: ['输入 1 缺少', '缺少描述'] },
    { key: '3', output: null, inputs: [i3], problems: ['缺少输出'] },
  ], [o1, i1, o2, i3], 1)

  it('splits picked keys into trainable and blocked; a missing caption alone is decided at launch', () => {
    expect(splitTrainable(rows, ['3', '1', '2'])).toEqual({
      trainable: ['1'],
      blocked: [{ key: '2', problems: ['输入 1 缺少'] }, { key: '3', problems: ['缺少输出'] }],
    })
  })

  it('ignores picked keys that no longer exist', () => {
    expect(splitTrainable(rows, ['9', '1'])).toEqual({ trainable: ['1'], blocked: [] })
  })

  it('collects outputs and all samples of the picked groups in row order', () => {
    expect(outputsOf(rows, ['2', '1', '3']).map(s => s.id)).toEqual(['o1', 'o2'])
    expect(samplesOf(rows, ['3', '1']).map(s => s.id)).toEqual(['o1', 'i1', 'i3'])
  })

  it('maps sample ids to their group keys once each', () => {
    expect(keysOfSamples(rows, ['i1', 'o1', 'i3'])).toEqual(['1', '3'])
  })

  it('reports the groups whose every sample was deleted', () => {
    expect(emptiedKeys(rows, ['o1', 'i3'])).toEqual(['3'])
    expect(emptiedKeys(rows, ['o1', 'i1', 'i3'])).toEqual(['1', '3'])
  })
})

describe('slotsUpdate', () => {
  const slots = ['人物', '背景', '道具']

  it('adds a new slot at the end', () => {
    expect(slotsUpdate(slots, { type: 'add', name: '光线' })).toEqual([
      { from: 1, name: '人物' }, { from: 2, name: '背景' }, { from: 3, name: '道具' }, { from: null, name: '光线' },
    ])
  })

  it('renames, moves and removes by 1-based index', () => {
    expect(slotsUpdate(slots, { type: 'rename', index: 2, name: '场景' })[1]).toEqual({ from: 2, name: '场景' })
    expect(slotsUpdate(slots, { type: 'move', index: 2, by: -1 })).toEqual([
      { from: 2, name: '背景' }, { from: 1, name: '人物' }, { from: 3, name: '道具' },
    ])
    expect(slotsUpdate(slots, { type: 'move', index: 3, by: 1 }).map(item => item.from)).toEqual([1, 2, 3])
    expect(slotsUpdate(slots, { type: 'remove', index: 1 })).toEqual([{ from: 2, name: '背景' }, { from: 3, name: '道具' }])
  })
})

describe('blockedSummary', () => {
  it('lists each blocked group with its reasons and folds the rest past the limit', () => {
    const blocked = [
      { key: '1', problems: ['缺少输出'] }, { key: '2', problems: ['输入 1 缺少', '输入 2 多于一张'] },
      { key: '3', problems: ['缺少输出'] },
    ]
    expect(blockedSummary(blocked, 2)).toBe('组 1：缺少输出\n组 2：输入 1 缺少、输入 2 多于一张\n…另有 1 组')
    expect(blockedSummary(blocked.slice(0, 1))).toBe('组 1：缺少输出')
  })
})
