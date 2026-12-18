import { describe, expect, it } from 'vitest'
import type { GroupRow } from './dataset/groups'
import {
  ADVANCED_DEFAULTS, SAMPLE_DEFAULTS, launchBlocked, launchDisabledReason, numbersProblem, optionsProblem, paramsProblem,
  rejectedGroups, resolutionProblem, runBody, sampleProblem,
} from './launch'
import { NousApiError } from '../../api/errors'

const PARAMS = { epochs: 3, repeat: 1, rank: 32, learning_rate: 0.0001, max_pixels: 1048576, save_steps: 0 }
const NEW_DEFAULTS = {
  gradient_accumulation_steps: 1, warm_up_steps: 5, weight_decay: 0.01,
  gradient_checkpointing_offload: false, optimizer: 'adamw', dataset_num_workers: 0,
}
const row = (key: string, problems: string[] = []): GroupRow => ({ key, cells: [[], []], problems })

describe('runBody', () => {
  it('sends sample ids for a plain dataset, exactly as before', () => {
    const body = runBody(false, PARAMS, 'job', 'd1', ['a', 'b'], false)
    expect(body).toEqual({ ...PARAMS, ...NEW_DEFAULTS, name: 'job', dataset_id: 'd1', sample_ids: ['a', 'b'], allow_blank: false })
    expect(Object.keys(body)).toEqual([...Object.keys(PARAMS), ...Object.keys(NEW_DEFAULTS), 'name', 'dataset_id', 'sample_ids', 'allow_blank'])
  })

  it('sends the default value of every new field, and no resolution, resume or samples', () => {
    const body = runBody(false, PARAMS, 'job', 'd1', ['a'], false)
    expect(body).toMatchObject(NEW_DEFAULTS)
    for (const key of ['height', 'width', 'min_pixels', 'resume_run', 'resume_checkpoint', 'auto_samples',
      'model_cpu_offload', 'trigger', 'keep_checkpoints']) {
      expect(key in body).toBe(false)
    }
  })

  it('sends height and width but never min_pixels for a fixed resolution', () => {
    const body = runBody(false, PARAMS, 'job', 'd1', ['a'], false,
      { ...ADVANCED_DEFAULTS, fixed: true, height: 768, width: 1024, min_pixels: 65536 })
    expect(body).toMatchObject({ height: 768, width: 1024 })
    expect('min_pixels' in body).toBe(false)
    expect('fixed' in body).toBe(false)
  })

  it('stops sending height and width once back on dynamic, keeping min_pixels', () => {
    const body = runBody(false, PARAMS, 'job', 'd1', ['a'], false,
      { ...ADVANCED_DEFAULTS, fixed: false, height: 768, width: 1024, min_pixels: 65536 })
    expect('height' in body || 'width' in body).toBe(false)
    expect(body).toMatchObject({ min_pixels: 65536 })
  })

  it('sends the resume pair', () => {
    const body = runBody(false, PARAMS, 'job', 'd1', ['a'], false, ADVANCED_DEFAULTS,
      { run: 'r1', checkpoint: 'step-500.safetensors', rank: 32 })
    expect(body).toMatchObject({ resume_run: 'r1', resume_checkpoint: 'step-500.safetensors' })
  })

  it('sends auto_samples with a group only for an edit dataset', () => {
    const samples = { ...SAMPLE_DEFAULTS, enabled: true, prompts: [' a cat ', 'dog'], group: '9' }
    const plain = runBody(false, PARAMS, 'job', 'd1', ['a'], false, ADVANCED_DEFAULTS, null, samples)
    expect(plain).toMatchObject({ auto_samples: { prompts: ['a cat', 'dog'], seed: 42, size: 768, steps: 25 } })
    expect('group' in (plain.auto_samples ?? {})).toBe(false)
    const edit = runBody(true, PARAMS, 'job', 'd1', ['2', '3'], false, ADVANCED_DEFAULTS, null, samples)
    expect(edit.auto_samples).toMatchObject({ group: '2' }) // 9 is no longer picked: falls back to the first
  })

  it('sends when the samples are rendered: after training by default, or during it', () => {
    const samples = { ...SAMPLE_DEFAULTS, enabled: true, prompts: ['a cat'] }
    expect(runBody(false, PARAMS, 'job', 'd1', ['a'], false, ADVANCED_DEFAULTS, null, samples).auto_samples)
      .toMatchObject({ when: 'after' })
    expect(runBody(false, PARAMS, 'job', 'd1', ['a'], false, ADVANCED_DEFAULTS, null, { ...samples, when: 'during' })
      .auto_samples).toMatchObject({ when: 'during' })
  })

  it('sends group keys and no sample ids for an edit dataset', () => {
    const body = runBody(true, PARAMS, 'job', 'd1', ['2', '10'], true)
    expect(body).toEqual({ ...PARAMS, ...NEW_DEFAULTS, name: 'job', dataset_id: 'd1', group_keys: ['2', '10'], allow_blank: true })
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

describe('resolutionProblem', () => {
  const fixed = { ...ADVANCED_DEFAULTS, fixed: true, height: 1024, width: 768 }

  it('accepts dynamic and a complete multiple-of-32 fixed resolution', () => {
    expect(resolutionProblem(ADVANCED_DEFAULTS, 1048576)).toBe('')
    expect(resolutionProblem(fixed, 1048576)).toBe('')
  })

  it('refuses a half-filled fixed resolution', () => {
    expect(resolutionProblem({ ...fixed, width: null }, 1048576)).toBe('固定分辨率需要同时填写宽和高')
    expect(resolutionProblem({ ...fixed, height: null, width: null }, 1048576)).toBe('固定分辨率需要同时填写宽和高')
  })

  it('refuses sizes that are not multiples of 32 or are out of range', () => {
    expect(resolutionProblem({ ...fixed, width: 770 }, 1048576)).toBe('固定分辨率的宽和高必须是 32 的倍数')
    expect(resolutionProblem({ ...fixed, width: 128 }, 1048576)).toBe('固定分辨率的宽和高须在 256–2048 之间')
  })

  it('ignores blank height and width on dynamic, and checks min against max pixels', () => {
    expect(resolutionProblem({ ...ADVANCED_DEFAULTS, height: null }, 1048576)).toBe('')
    expect(resolutionProblem({ ...ADVANCED_DEFAULTS, min_pixels: 2000000 }, 1048576)).toBe('最小像素数不能大于最大像素数')
    expect(resolutionProblem({ ...ADVANCED_DEFAULTS, min_pixels: 1000 }, 1048576)).toBe('最小像素数须为不小于 65536 的整数')
  })

  it('refuses NaN and fractional sizes instead of letting them through', () => {
    expect(resolutionProblem({ ...fixed, width: NaN }, 1048576)).toBe('固定分辨率需要同时填写宽和高')
    expect(resolutionProblem({ ...fixed, width: 768.5 }, 1048576)).toBe('固定分辨率的宽和高必须是 32 的倍数')
    expect(resolutionProblem({ ...ADVANCED_DEFAULTS, min_pixels: NaN }, 1048576)).toBe('最小像素数须为不小于 65536 的整数')
  })
})

describe('launch settings reasons', () => {
  it('reports blank sample prompts only while auto samples are on', () => {
    expect(sampleProblem(SAMPLE_DEFAULTS)).toBe('')
    expect(sampleProblem({ ...SAMPLE_DEFAULTS, enabled: true })).toBe('样图提示词不能为空')
    expect(sampleProblem({ ...SAMPLE_DEFAULTS, enabled: true, prompts: ['x'] })).toBe('')
  })

  it('asks for the checkpoint of a chosen resume run', () => {
    expect(paramsProblem(PARAMS, ADVANCED_DEFAULTS, { run: 'r', checkpoint: '' }, SAMPLE_DEFAULTS)).toBe('选择续训的 checkpoint')
  })

  it('keeps 开始训练 disabled with that reason, after the name', () => {
    const ready = { canQueue: true, loading: false, count: 2, name: 'job', edit: false, blocked: [] }
    expect(launchDisabledReason({ ...ready, problem: '固定分辨率需要同时填写宽和高' })).toBe('固定分辨率需要同时填写宽和高')
    expect(launchDisabledReason({ ...ready, name: '', problem: 'x' })).toBe('填写任务名称')
  })
})

describe('numbersProblem', () => {
  it('is empty for the defaults', () => {
    expect(numbersProblem(PARAMS, ADVANCED_DEFAULTS)).toBe('')
    expect(numbersProblem(PARAMS, { ...ADVANCED_DEFAULTS, weight_decay: 0.0005 })).toBe('')
  })

  it('names a blank field, including the ones folded into 高级参数', () => {
    expect(numbersProblem({ ...PARAMS, learning_rate: NaN }, ADVANCED_DEFAULTS)).toBe('学习率未填写')
    expect(numbersProblem({ ...PARAMS, save_steps: NaN }, ADVANCED_DEFAULTS)).toBe('每几步保存未填写')
    expect(numbersProblem({ ...PARAMS, max_pixels: NaN }, ADVANCED_DEFAULTS)).toBe('最大像素数未填写')
    expect(numbersProblem({ ...PARAMS, epochs: NaN }, ADVANCED_DEFAULTS)).toBe('训练轮数未填写')
    expect(numbersProblem(PARAMS, { ...ADVANCED_DEFAULTS, gradient_accumulation_steps: NaN })).toBe('梯度累积未填写')
    expect(numbersProblem(PARAMS, { ...ADVANCED_DEFAULTS, warm_up_steps: NaN })).toBe('预热步数未填写')
    expect(numbersProblem(PARAMS, { ...ADVANCED_DEFAULTS, weight_decay: NaN })).toBe('权重衰减未填写')
  })

  it('names fractional and out-of-range values with the server range', () => {
    expect(numbersProblem({ ...PARAMS, save_steps: 2.5 }, ADVANCED_DEFAULTS)).toBe('每几步保存须为整数')
    expect(numbersProblem({ ...PARAMS, learning_rate: 0 }, ADVANCED_DEFAULTS)).toBe('学习率须大于 0 且不超过 0.01')
    expect(numbersProblem({ ...PARAMS, max_pixels: 1000 }, ADVANCED_DEFAULTS)).toBe('最大像素数须在 65536–4194304 之间')
    expect(numbersProblem(PARAMS, { ...ADVANCED_DEFAULTS, weight_decay: 0.2 })).toBe('权重衰减须在 0–0.1 之间')
  })

  it('becomes the disabled reason of 开始训练', () => {
    const problem = paramsProblem({ ...PARAMS, learning_rate: NaN }, ADVANCED_DEFAULTS, null, SAMPLE_DEFAULTS)
    const ready = { canQueue: true, loading: false, count: 2, name: 'job', edit: false, blocked: [] }
    expect(launchDisabledReason({ ...ready, problem })).toBe('学习率未填写')
  })
})

describe('optimizer, loader workers, trigger and checkpoint retention', () => {
  it('sends the chosen optimizer and worker count', () => {
    const body = runBody(false, PARAMS, 'job', 'd1', ['a'], false,
      { ...ADVANCED_DEFAULTS, optimizer: 'sgd', dataset_num_workers: 4 })
    expect(body).toMatchObject({ optimizer: 'sgd', dataset_num_workers: 4 })
  })

  it('sends a trimmed trigger word only when one is filled in', () => {
    expect(runBody(false, PARAMS, 'job', 'd1', ['a'], false, { ...ADVANCED_DEFAULTS, trigger: '  ohwx  ' }).trigger)
      .toBe('ohwx')
    expect('trigger' in runBody(false, PARAMS, 'job', 'd1', ['a'], false, { ...ADVANCED_DEFAULTS, trigger: '   ' }))
      .toBe(false)
  })

  it('sends keep_checkpoints only when set (blank keeps every checkpoint)', () => {
    expect(runBody(false, PARAMS, 'job', 'd1', ['a'], false, { ...ADVANCED_DEFAULTS, keep_checkpoints: 3 }).keep_checkpoints)
      .toBe(3)
    expect(ADVANCED_DEFAULTS.keep_checkpoints).toBeNull()
  })

  it('names what the server would refuse', () => {
    expect(optionsProblem(ADVANCED_DEFAULTS)).toBe('')
    expect(numbersProblem(PARAMS, { ...ADVANCED_DEFAULTS, dataset_num_workers: 9 })).toBe('数据加载线程数须在 0–8 之间')
    expect(numbersProblem(PARAMS, { ...ADVANCED_DEFAULTS, dataset_num_workers: NaN })).toBe('数据加载线程数未填写')
    expect(optionsProblem({ ...ADVANCED_DEFAULTS, keep_checkpoints: 0 })).toBe('保留的 checkpoint 数须为 1–100 的整数')
    expect(optionsProblem({ ...ADVANCED_DEFAULTS, keep_checkpoints: 2.5 })).toBe('保留的 checkpoint 数须为 1–100 的整数')
    expect(optionsProblem({ ...ADVANCED_DEFAULTS, trigger: 'a'.repeat(101) })).toBe('触发词最多 100 个字符')
    expect(optionsProblem({ ...ADVANCED_DEFAULTS, trigger: 'a\nb' })).toBe('触发词不能包含换行或控制字符')
    expect(paramsProblem(PARAMS, { ...ADVANCED_DEFAULTS, keep_checkpoints: 0 }, null, SAMPLE_DEFAULTS))
      .toBe('保留的 checkpoint 数须为 1–100 的整数')
  })
})
