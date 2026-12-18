import { describe, expect, it } from 'vitest'
import { ADVANCED_DEFAULTS, buildInputs, dialogText, parseScript, previewRequest, type TtsDraft } from './ttsRequest'

const base: TtsDraft = {
  mode: 'read', model: 'fishaudio_drama3', text: '你好。', lines: [], speakerVoices: ['', ''],
  voice: '', inlineAudio: '', inlineText: '', temperature: 0.7, topP: 0.7, seed: '', ...ADVANCED_DEFAULTS,
}

describe('buildInputs', () => {
  it('sends only what read mode needs and leaves default sampling to the model', () => {
    expect(buildInputs(base)).toEqual({
      inputs: { mode: 'read', model: 'fishaudio_drama3', text: '你好。' }, problems: [] })
  })

  it('sends changed sampling and a valid seed', () => {
    const { inputs, problems } = buildInputs({ ...base, temperature: 0.5, topP: 0.9, seed: ' 42 ' })
    expect(inputs).toMatchObject({ temperature: 0.5, top_p: 0.9, seed: 42 })
    expect(problems).toEqual([])
    expect(buildInputs({ ...base, seed: '-1' }).problems).toEqual(['种子要是非负整数'])
    expect(buildInputs({ ...base, seed: '1.5' }).problems).toEqual(['种子要是非负整数'])
  })

  it('refuses empty, oversized and multi-speaker text outside dialog mode', () => {
    expect(buildInputs({ ...base, text: '  ' }).problems).toEqual(['文本不能为空'])
    expect(buildInputs({ ...base, text: 'x'.repeat(8001) }).problems[0]).toContain('最多 8000')
    expect(buildInputs({ ...base, text: '<|speaker:0|>a<|speaker:1|>b' }).problems[0]).toContain('多角色')
  })

  it('clone mode needs a library voice or an inline clip with its transcript', () => {
    const clone = { ...base, mode: 'clone' as const }
    expect(buildInputs(clone).problems).toEqual(['选一个音色,或上传一段参考音'])
    expect(buildInputs({ ...clone, voice: '主播' }).inputs).toMatchObject({ voice: '主播' })
    expect(buildInputs({ ...clone, inlineAudio: 'data:audio/wav;base64,AA' }).problems)
      .toEqual(['参考音要配上它的逐字稿'])
    const inline = buildInputs({ ...clone, inlineAudio: 'data:audio/wav;base64,AA', inlineText: ' 稿 ' })
    expect(inline.problems).toEqual([])
    expect(inline.inputs).toMatchObject({ reference_audio: 'data:audio/wav;base64,AA', reference_text: '稿' })
    expect(inline.inputs).not.toHaveProperty('voice')
  })

  it('dialog mode joins lines with speaker tags and lists voices by speaker', () => {
    const dialog: TtsDraft = { ...base, mode: 'dialog', speakerVoices: ['', '乙', ''],
      lines: [{ speaker: 0, text: ' 你来了 ' }, { speaker: 1, text: '' }, { speaker: 1, text: '嗯' }] }
    const { inputs, problems } = buildInputs(dialog)
    expect(problems).toEqual([])
    expect(inputs.text).toBe('<|speaker:0|>你来了<|speaker:1|>嗯')
    expect(inputs.voices).toBe(',乙')
    expect(buildInputs({ ...dialog, speakerVoices: ['', ''] }).inputs).not.toHaveProperty('voices')
    expect(buildInputs({ ...dialog, lines: [{ speaker: 0, text: '' }] }).problems).toEqual(['至少写一句台词'])
    expect(buildInputs({ ...dialog, lines: [{ speaker: 5, text: 'a' }] }).problems)
      .toEqual(['有台词用了不存在的角色'])
  })
})

describe('parseScript', () => {
  it('splits a tagged script and gives untagged leading text to speaker 0', () => {
    expect(parseScript('开场。<|speaker:1|>你好\n<|speaker:0|> 再见 <|speaker:2|>')).toEqual([
      { speaker: 0, text: '开场。' }, { speaker: 1, text: '你好' }, { speaker: 0, text: '再见' }])
    expect(parseScript('   ')).toEqual([])
  })

  it('round-trips with dialogText', () => {
    const lines = [{ speaker: 0, text: 'a' }, { speaker: 3, text: 'b' }]
    expect(parseScript(dialogText(lines))).toEqual(lines)
  })
})

it('previewRequest shortens the inline clip but keeps the rest', () => {
  const text = previewRequest('nous-tts-all-in-one', { mode: 'clone', text: 'a',
    reference_audio: `data:audio/wav;base64,${'A'.repeat(500)}` })
  expect(text).toContain('POST /v1/services/nous-tts-all-in-one/predictions')
  expect(text).toContain('字符)')
  expect(text.length).toBeLessThan(400)
})

describe('advanced options', () => {
  it('are left out while they hold the model defaults', () => {
    expect(buildInputs({ ...base, text: '你好' }).inputs).toEqual({ mode: 'read', model: 'fishaudio_drama3', text: '你好' })
  })
  it('are sent once set', () => {
    const { inputs, problems } = buildInputs({ ...base, text: '你好', topK: '50', maxNewTokens: '512', singleChunk: true })
    expect(problems).toEqual([])
    expect(inputs).toMatchObject({ top_k: 50, max_new_tokens: 512, single_chunk: true })
  })
  it.each([['topK', '0'], ['topK', '201'], ['topK', '1.5'], ['maxNewTokens', '10'], ['maxNewTokens', 'abc']])(
    'refuse %s = %s', (field, value) => {
      expect(buildInputs({ ...base, text: '你好', [field]: value }).problems).toHaveLength(1)
    })
})
