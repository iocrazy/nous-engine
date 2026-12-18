import { describe, expect, it } from 'vitest'
import {
  emptyInput, previewBlockReason, previewBody, syncInput, uploadCountError, withGroup, withUpload, withUploadError,
} from './previewInput'

const BASE = { checkpoint: 'epoch-1.safetensors', prompt: 'p', seed: 42 }

describe('preview input state', () => {
  it('choosing a group clears an upload and vice versa', () => {
    const uploaded = withUpload('r1', 'a'.repeat(32), ['x.png'])
    expect(withGroup('r1', '7')).toEqual({ runId: 'r1', group: '7', token: '', files: [], error: '' })
    expect(uploaded).toEqual({ runId: 'r1', group: '', token: 'a'.repeat(32), files: ['x.png'], error: '' })
  })

  it('a failed upload leaves neither source chosen and keeps the message', () => {
    expect(withUploadError('r1', '单张素材最大 24 MiB'))
      .toEqual({ runId: 'r1', group: '', token: '', files: [], error: '单张素材最大 24 MiB' })
  })

  it('resets when the selected run changes, and keeps the same object otherwise', () => {
    const state = withGroup('r1', '7')
    expect(syncInput(state, 'r1')).toBe(state)
    expect(syncInput(state, 'r2')).toEqual(emptyInput('r2'))
  })
})

describe('uploadCountError', () => {
  it('accepts 1 to 4 images', () => {
    expect(uploadCountError(0)).toBe('请选择 1–4 张输入图')
    expect(uploadCountError(1)).toBe('')
    expect(uploadCountError(4)).toBe('')
    expect(uploadCountError(5)).toBe('请选择 1–4 张输入图')
  })
})

describe('previewBody', () => {
  it('is unchanged for a plain run', () => {
    expect(previewBody(BASE, false, withGroup('r1', '7'))).toEqual(BASE)
  })

  it('sends exactly one source for an edit run', () => {
    expect(previewBody(BASE, true, withGroup('r1', '7'))).toEqual({ ...BASE, group: '7', inputs_token: null })
    const token = 'b'.repeat(32)
    expect(previewBody(BASE, true, withUpload('r1', token, ['x.png']))).toEqual({ ...BASE, group: null, inputs_token: token })
  })
})

describe('previewBlockReason', () => {
  it('asks for a prompt first, then an input source for edit runs', () => {
    expect(previewBlockReason({ edit: false, input: emptyInput('r1'), prompt: ' ', uploading: false })).toBe('填写对比提示词')
    expect(previewBlockReason({ edit: false, input: emptyInput('r1'), prompt: 'p', uploading: false })).toBe('')
    expect(previewBlockReason({ edit: true, input: emptyInput('r1'), prompt: 'p', uploading: false }))
      .toBe('先选择样本组或上传输入图')
    expect(previewBlockReason({ edit: true, input: emptyInput('r1'), prompt: 'p', uploading: true })).toBe('正在上传输入图')
    expect(previewBlockReason({ edit: true, input: withGroup('r1', '7'), prompt: 'p', uploading: false })).toBe('')
  })
})
