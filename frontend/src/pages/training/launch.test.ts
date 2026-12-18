import { describe, expect, it } from 'vitest'
import type { GroupRow } from './dataset/groups'
import { launchBlocked, launchDisabledReason, rejectedGroups, runBody } from './launch'
import { NousApiError } from '../../api/errors'

const PARAMS = { epochs: 3, repeat: 1, rank: 32, learning_rate: 0.0001, max_pixels: 1048576, save_steps: 0 }
const row = (key: string, problems: string[] = []): GroupRow => ({ key, cells: [[], []], problems })

describe('runBody', () => {
  it('sends sample ids for a plain dataset, exactly as before', () => {
    const body = runBody(false, PARAMS, 'job', 'd1', ['a', 'b'], false)
    expect(body).toEqual({ ...PARAMS, name: 'job', dataset_id: 'd1', sample_ids: ['a', 'b'], allow_blank: false })
    expect(Object.keys(body)).toEqual([...Object.keys(PARAMS), 'name', 'dataset_id', 'sample_ids', 'allow_blank'])
  })

  it('sends group keys and no sample ids for an edit dataset', () => {
    const body = runBody(true, PARAMS, 'job', 'd1', ['2', '10'], true)
    expect(body).toEqual({ ...PARAMS, name: 'job', dataset_id: 'd1', group_keys: ['2', '10'], allow_blank: true })
    expect('sample_ids' in body).toBe(false)
  })
})

describe('launchBlocked', () => {
  const rows = [row('1'), row('2', ['缺少描述']), row('3', ['输入 1 缺少', '缺少描述'])]

  it('blocks groups without a caption unless blank captions are allowed', () => {
    expect(launchBlocked(rows, ['1', '2'], false)).toEqual([{ key: '2', problems: ['缺少描述'] }])
    expect(launchBlocked(rows, ['1', '2'], true)).toEqual([])
  })

  it('keeps other problems even with blank captions allowed, in picked order', () => {
    expect(launchBlocked(rows, ['3', '2'], true)).toEqual([{ key: '3', problems: ['输入 1 缺少'] }])
    expect(launchBlocked(rows, ['3', '2'], false)).toEqual([
      { key: '3', problems: ['输入 1 缺少', '缺少描述'] }, { key: '2', problems: ['缺少描述'] },
    ])
  })

  it('reports a key the dataset no longer has, like the server', () => {
    expect(launchBlocked(rows, ['9'], false)).toEqual([{ key: '9', problems: ['样本组不存在'] }])
  })
})

describe('launchDisabledReason', () => {
  const ready = { canQueue: true, loading: false, count: 2, name: 'job', edit: true, blocked: [] }

  it('is empty when the launch can go', () => {
    expect(launchDisabledReason(ready)).toBe('')
  })

  it('names the first thing in the way', () => {
    expect(launchDisabledReason({ ...ready, canQueue: false })).toBe('训练环境未就绪，见上方检查')
    expect(launchDisabledReason({ ...ready, count: 0 })).toBe('先在数据集页选择组')
    expect(launchDisabledReason({ ...ready, count: 0, edit: false })).toBe('先在数据集页选择素材')
    expect(launchDisabledReason({ ...ready, name: '  ' })).toBe('填写任务名称')
  })

  it('waits for the selected dataset to load', () => {
    expect(launchDisabledReason({ ...ready, loading: true })).toBe('数据集加载中')
    expect(launchDisabledReason({ ...ready, loading: true, edit: false })).toBe('数据集加载中')
  })

  it('points at the blank-caption switch when captions are the only problem', () => {
    expect(launchDisabledReason({ ...ready, blocked: [{ key: '2', problems: ['缺少描述'] }] }))
      .toBe('1 组缺少描述：勾选「允许空描述」或先补描述')
    expect(launchDisabledReason({ ...ready, blocked: [{ key: '3', problems: ['输入 1 缺少'] }] }))
      .toBe('1 组不能训练，见下方标记')
  })
})

describe('rejectedGroups', () => {
  it('reads detail.groups of a 422 body', () => {
    const groups = [{ key: '2', problems: ['缺少描述'] }]
    const error = new NousApiError({ detail: { message: '有样本组不能训练', groups } }, 422)
    expect(rejectedGroups(error)).toEqual(groups)
  })

  it('is empty for other errors', () => {
    expect(rejectedGroups(new Error('x'))).toEqual([])
    expect(rejectedGroups(null)).toEqual([])
    expect(rejectedGroups(new NousApiError({ detail: { message: 'm' } }, 422))).toEqual([])
  })
})
