// nous-tts-all-in-one 的 Playground 状态 → 请求入参。规则与后端
// `services/tts_suite.py::parse_request` 对齐:这里先拦一遍,免得提交了才在任务里失败。

export type TtsMode = 'read' | 'clone' | 'dialog'

export interface DialogLine { speaker: number; text: string }

export interface TtsDraft {
  mode: TtsMode
  model: string
  /** read / clone 的文本 */
  text: string
  /** dialog 的逐句 */
  lines: DialogLine[]
  /** dialog:下标 = 角色序号,值 = 音色名,'' = 用模型自己的声音 */
  speakerVoices: string[]
  /** clone:音色库里的名字;'' = 用下面随请求带的参考音 */
  voice: string
  inlineAudio: string
  inlineText: string
  temperature: number
  topP: number
  /** 空串 = 不固定 */
  seed: string
  /** 两个可选整数:空串 = 用模型默认 */
  topK: string
  maxNewTokens: string
  /** 整段一次生成,不切块 */
  singleChunk: boolean
}

export const ADVANCED_DEFAULTS = { topK: '', maxNewTokens: '', singleChunk: false }
/** [草稿字段, 入参名, 界面名, 下限, 上限] —— 范围与后端 parse_request 一致。 */
const INTEGER_OPTIONS = [
  ['topK', 'top_k', 'Top K', 1, 200],
  ['maxNewTokens', 'max_new_tokens', '最大帧数', 64, 2048],
] as const

export const MAX_TEXT_CHARS = 8000
export const MAX_SPEAKERS = 16
export const DEFAULT_SAMPLING = 0.7
const TAG = /<\|speaker:(\d+)\|>/g

export function dialogText(lines: DialogLine[]): string {
  return lines.filter(l => l.text.trim()).map(l => `<|speaker:${l.speaker}|>${l.text.trim()}`).join('')
}

/** 整段剧本(`<|speaker:0|>…<|speaker:1|>…`)→ 逐句。第一个标签之前的文字算角色 0。 */
export function parseScript(raw: string): DialogLine[] {
  const lines: DialogLine[] = []
  let speaker = 0
  let last = 0
  const push = (text: string) => { if (text.trim()) lines.push({ speaker, text: text.trim() }) }
  for (const m of raw.matchAll(TAG)) {
    push(raw.slice(last, m.index))
    speaker = Number(m[1])
    last = m.index + m[0].length
  }
  push(raw.slice(last))
  return lines
}

export function requestText(d: TtsDraft): string {
  return d.mode === 'dialog' ? dialogText(d.lines) : d.text.trim()
}

/** 入参 + 现在还不能提交的原因(空 = 可以提交)。 */
export function buildInputs(d: TtsDraft): { inputs: Record<string, unknown>; problems: string[] } {
  const problems: string[] = []
  const text = requestText(d)
  const inputs: Record<string, unknown> = { mode: d.mode, model: d.model, text }
  if (!text) problems.push(d.mode === 'dialog' ? '至少写一句台词' : '文本不能为空')
  if (text.length > MAX_TEXT_CHARS) problems.push(`文本最多 ${MAX_TEXT_CHARS} 个字符,现在 ${text.length}`)
  if (d.mode !== 'dialog' && new Set([...text.matchAll(TAG)].map(m => m[1])).size > 1) {
    problems.push('这个模式只有一个角色,多角色请用「多角色对白」')
  }

  if (d.mode === 'clone') {
    if (d.voice) {
      inputs.voice = d.voice
    } else if (d.inlineAudio) {
      inputs.reference_audio = d.inlineAudio
      inputs.reference_text = d.inlineText.trim()
      if (!d.inlineText.trim()) problems.push('参考音要配上它的逐字稿')
    } else {
      problems.push('选一个音色,或上传一段参考音')
    }
  }
  if (d.mode === 'dialog') {
    const used = d.lines.filter(l => l.text.trim()).map(l => l.speaker)
    if (used.some(s => s >= d.speakerVoices.length)) problems.push('有台词用了不存在的角色')
    const voices = [...d.speakerVoices]
    while (voices.length && !voices[voices.length - 1]) voices.pop()
    if (voices.length) inputs.voices = voices.join(',')
  }

  if (d.temperature !== DEFAULT_SAMPLING) inputs.temperature = d.temperature
  if (d.topP !== DEFAULT_SAMPLING) inputs.top_p = d.topP
  if (d.seed.trim()) {
    const seed = Number(d.seed)
    if (Number.isInteger(seed) && seed >= 0) inputs.seed = seed
    else problems.push('种子要是非负整数')
  }
  for (const [field, key, label, low, high] of INTEGER_OPTIONS) {
    const raw = d[field].trim()
    if (!raw) continue
    const value = Number(raw)
    if (Number.isInteger(value) && value >= low && value <= high) inputs[key] = value
    else problems.push(`${label}要是 ${low}–${high} 的整数`)
  }
  if (d.singleChunk) inputs.single_chunk = true
  return { inputs, problems }
}

/** 请求预览:参考音的 base64 只留开头,免得一屏都是乱码。 */
export function previewRequest(serviceName: string, inputs: Record<string, unknown>): string {
  const shown = { ...inputs }
  if (typeof shown.reference_audio === 'string' && shown.reference_audio.length > 60) {
    shown.reference_audio = `${shown.reference_audio.slice(0, 40)}…(${shown.reference_audio.length} 字符)`
  }
  return `POST /v1/services/${serviceName}/predictions\nPrefer: respond-async\n\n${
    JSON.stringify({ input: shown }, null, 2)}`
}
