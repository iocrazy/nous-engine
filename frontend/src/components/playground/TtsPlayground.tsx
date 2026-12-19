import { useMemo, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { Dices, Download, Mic, Play, Plus, Trash2, Upload, X } from 'lucide-react'
import { useComfyHealth } from '../../api/comfyTemplates'
import { useEngines, useLoadEngine, useUnloadEngine } from '../../api/engines'
import {
  MAX_CLIPS_PER_VOICE, clipAudioUrl, useDeleteClip, useDeleteVoice, useSaveClip, useVoiceLibrary,
  type LibraryVoice, useTtsComfyHosting,
} from '../../api/voiceLibrary'
import {
  ADVANCED_DEFAULTS, DEFAULT_SAMPLING, MAX_SPEAKERS, MAX_TEXT_CHARS, buildInputs, parseScript, previewRequest, requestText,
  type DialogLine, type TtsDraft, type TtsMode,
} from './ttsRequest'
import './TtsPlayground.css'

/** 这个 Playground 认识的模型(后端 `tts_suite.MODELS` 里登记的才会出现在服务的入参里)。 */
const MODEL_INFO: Record<string, { label: string; note: string }> = {
  fishaudio_drama3: { label: 'Fish Audio Drama 3', note: 'GPU 1 · 约 43 GiB · 44.1 kHz' },
}

const MODES: { id: TtsMode; label: string; help: string }[] = [
  { id: 'read', label: '朗读', help: '不给参考音,用模型自己的声音读一段文字。' },
  { id: 'clone', label: '音色克隆', help: '用音色库里的一个音色,或随请求带一段参考音,读一段文字。' },
  { id: 'dialog', label: '多角色对白', help: '逐句指定角色,每个角色可以配一个音色;不配就用模型自己的声音。' },
]

const TAGS = ['[sighs]', '[laughs]', '[whisper]', '[angry]', '[excited]', '[pause]']

export interface TtsResult {
  audio_url?: string
  duration_seconds?: number
  sample_rate?: number
  chars?: number
}

export interface TtsPlaygroundProps {
  serviceName: string
  /** 服务入参里 `model` 的可选值;空 = 只有默认模型。 */
  models: string[]
  running: boolean
  onRun: (inputs: Record<string, unknown>) => void
  /** 运行状态(轮询进度 / 错误),由服务页给。 */
  activity?: ReactNode
  result?: TtsResult
}

function readAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(reader.error ?? new Error('读不了这个文件'))
    reader.readAsDataURL(file)
  })
}

function clipSummary(voice: LibraryVoice): string {
  const seconds = voice.clips.reduce((sum, c) => sum + (c.seconds ?? 0), 0)
  return `${voice.clips.length} 段${seconds ? ` · ${seconds.toFixed(0)} 秒` : ''}`
}

/** 后端 `_loading_states` 的英文阶段名与 `_load_phase_detail` 的「加载中」→ 显示的中文。 */
const LOAD_PHASE_TEXT: Record<string, string> = {
  'Starting...': '启动中…',
  'Loading model...': '加载中…',
  'Applying launch parameters...': '正在应用启动参数…',
  '加载中': '加载中…',
}

function ModelPanel({ model, models, onModel }: {
  model: string; models: string[]; onModel: (m: string) => void
}) {
  const engines = useEngines()
  const comfy = useComfyHealth()
  const load = useLoadEngine()
  const unload = useUnloadEngine()
  const hosting = useTtsComfyHosting()
  const engine = engines.data?.find(e => e.name === model)
  const status = engine?.status ?? (engines.isLoading ? undefined : 'unloaded')
  const rendering = !!comfy.data?.running_render || (comfy.data?.queue_depth ?? 0) > 0
  // 引擎里没有这份模型、而 ComfyUI 里装了它的节点:请求交给 ComfyUI,不需要先加载。
  const hosted = !!hosting.data?.[model] && (status === 'unloaded' || status === 'failed')
  const label = status === 'loaded' ? '已加载' : status === 'loading' ? '加载中…'
    : hosted ? '由 ComfyUI 托管'
    : status === 'failed' ? '加载失败' : status === 'unloaded' ? '未加载' : '查询中…'
  const rawDetail = engine?.status_detail ?? ''
  const detail = LOAD_PHASE_TEXT[rawDetail] ?? rawDetail
  // 加载在排队(等另一个加载 / 等渲染):那条 detail 已经说清楚了,不再叠一句通用提示。
  const waiting = status === 'loading' && detail.startsWith('等待')
  return (
    <section className="tts-block" aria-label="模型">
      <h3>模型</h3>
      {models.length > 1 && (
        <select aria-label="选择模型" value={model} onChange={e => onModel(e.target.value)}>
          {models.map(m => <option key={m} value={m}>{MODEL_INFO[m]?.label ?? m}</option>)}
        </select>
      )}
      <div className="tts-model">
        <strong>{MODEL_INFO[model]?.label ?? model}</strong>
        <span className="tts-badge" data-state={hosted ? 'hosted' : status ?? 'unknown'}>{label}</span>
        <small>{MODEL_INFO[model]?.note}</small>
      </div>
      {status === 'loaded' ? (
        <button type="button" disabled={unload.isPending} onClick={() => unload.mutate(model)}>卸载</button>
      ) : (
        <button type="button" className="tts-primary"
          disabled={status !== 'unloaded' && status !== 'failed' || load.isPending}
          onClick={() => load.mutate(model)}>{hosted ? '改由引擎加载' : '加载模型'}</button>
      )}
      {status !== 'loaded' && !waiting && (
        <p className="tts-hint" role="status">
          {rendering
            ? hosted
              ? 'ComfyUI 正在出图,语音请求排在它后面。'
              : 'ComfyUI 正在出图,现在加载会等它渲染完再开始。'
            : hosted
              ? '请求交给 ComfyUI:第一次约 30 秒,之后和出图排同一条队,出图要显存时它自动让位。也可以改由引擎加载一份独占的(约 43 GiB),ComfyUI 会先自动让出显存,期间它基本不能出图。'
            : '加载约 40 秒。加载后 GPU 1 只剩 2–6 GiB,ComfyUI 暂时不能出图;闲置 1 小时自动卸载。'}
        </p>
      )}
      {detail && detail !== label && (engine?.status === 'failed'
        ? <p className="tts-error" role="alert">{detail}</p>
        // 未加载 / 加载中也说原因与阶段:为 ComfyUI 让出了 GPU 1、在等渲染结束、启动中
        // (徽标已写「加载中…」的不重复;列表缓存约 30 秒,可能滞后)。
        : engine?.status !== 'loaded' && <p className="tts-hint">{detail}</p>)}
    </section>
  )
}

function VoiceLibraryPanel({ voices }: { voices: LibraryVoice[] }) {
  const save = useSaveClip()
  const deleteVoice = useDeleteVoice()
  const deleteClip = useDeleteClip()
  const [open, setOpen] = useState<string | null>(null)
  const [target, setTarget] = useState('')   // '' = 新音色
  const [name, setName] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [text, setText] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)
  const full = voices.find(v => v.id === target)?.clips.length === MAX_CLIPS_PER_VOICE
  const ready = !!file && !!text.trim() && (!!target || !!name.trim()) && !full

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!ready || !file) return
    save.mutate({ voiceId: target || undefined, name: name.trim(), file, text: text.trim() }, {
      onSuccess: () => {
        setName(''); setFile(null); setText('')
        if (fileInput.current) fileInput.current.value = ''
      },
    })
  }

  return (
    <section className="tts-block" aria-label="音色库">
      <h3>音色库 <small>{voices.length}</small></h3>
      {voices.length === 0 && <p className="tts-hint">还没有音色。存一段参考音和它的逐字稿,就是一个音色。</p>}
      <ul className="tts-voices">
        {voices.map(v => (
          <li key={v.id}>
            <div className="tts-voice-row">
              <button type="button" className="tts-link" aria-expanded={open === v.id}
                onClick={() => setOpen(open === v.id ? null : v.id)}>{v.name}</button>
              <small>{clipSummary(v)}</small>
              <button type="button" className="tts-icon" aria-label={`删除音色 ${v.name}`}
                onClick={() => { if (window.confirm(`删除音色「${v.name}」和它的全部参考音?`)) deleteVoice.mutate(v.id) }}>
                <Trash2 size={13} />
              </button>
            </div>
            {open === v.id && v.clips.map((c, i) => (
              <div className="tts-clip" key={c.id}>
                <audio controls preload="none" src={clipAudioUrl(v.id, c.id)} aria-label={`${v.name} 第 ${i + 1} 段`} />
                <p>{c.text}</p>
                <button type="button" className="tts-icon" aria-label={`删除 ${v.name} 第 ${i + 1} 段`}
                  onClick={() => deleteClip.mutate({ voiceId: v.id, clipId: c.id })}><X size={13} /></button>
              </div>
            ))}
          </li>
        ))}
      </ul>
      <form className="tts-save" onSubmit={submit} aria-label="存入音色库">
        <select aria-label="存到哪个音色" value={target} onChange={e => setTarget(e.target.value)}>
          <option value="">新音色…</option>
          {voices.map(v => <option key={v.id} value={v.id}>加到「{v.name}」</option>)}
        </select>
        {!target && <input aria-label="音色名" placeholder="音色名(不能含逗号)" maxLength={100}
          value={name} onChange={e => setName(e.target.value)} />}
        <input ref={fileInput} aria-label="参考音文件" type="file" accept=".wav,.mp3,.flac,.ogg,audio/*"
          onChange={e => setFile(e.target.files?.[0] ?? null)} />
        <textarea aria-label="参考音的逐字稿" rows={2} placeholder="这段参考音里说的每一个字"
          value={text} onChange={e => setText(e.target.value)} />
        <button type="submit" disabled={!ready || save.isPending}>
          <Upload size={13} />{save.isPending ? '正在保存…' : '存入音色库'}
        </button>
        {full && <p className="tts-hint">这个音色已经有 {MAX_CLIPS_PER_VOICE} 段,先删一段。</p>}
        {save.isError && <p className="tts-error" role="alert">{(save.error as Error).message}</p>}
        {(deleteVoice.isError || deleteClip.isError)
          && <p className="tts-error" role="alert">删除失败:{((deleteVoice.error ?? deleteClip.error) as Error).message}</p>}
        <p className="tts-hint">WAV / MP3 / FLAC / OGG,每段最长 60 秒,一个音色最多 {MAX_CLIPS_PER_VOICE} 段。</p>
      </form>
    </section>
  )
}

export default function TtsPlayground({ serviceName, models, running, onRun, activity, result }: TtsPlaygroundProps) {
  const library = useVoiceLibrary()
  const voices = useMemo(() => library.data ?? [], [library.data])
  const usable = voices.filter(v => v.clips.length > 0)
  const engines = useEngines()
  const [draft, setDraft] = useState<TtsDraft>(() => ({
    mode: 'read', model: models[0] ?? 'fishaudio_drama3', text: '',
    lines: [{ speaker: 0, text: '' }, { speaker: 1, text: '' }], speakerVoices: ['', ''],
    voice: '', inlineAudio: '', inlineText: '',
    temperature: DEFAULT_SAMPLING, topP: DEFAULT_SAMPLING, seed: '', ...ADVANCED_DEFAULTS,
  }))
  const [inlineName, setInlineName] = useState('')
  const [script, setScript] = useState('')
  const [fileError, setFileError] = useState('')
  const focused = useRef<{ el: HTMLTextAreaElement | HTMLInputElement; line: number | null } | null>(null)
  const set = (patch: Partial<TtsDraft>) => setDraft(d => ({ ...d, ...patch }))
  const setLine = (i: number, patch: Partial<DialogLine>) =>
    setDraft(d => ({ ...d, lines: d.lines.map((l, j) => j === i ? { ...l, ...patch } : l) }))

  const { inputs, problems } = buildInputs(draft)
  const hosting = useTtsComfyHosting()
  const loaded = engines.data?.find(e => e.name === draft.model)?.status === 'loaded'
    || !!hosting.data?.[draft.model]
  const mode = MODES.find(m => m.id === draft.mode) ?? MODES[0]
  const chars = requestText(draft).length

  const pickInline = async (file: File | undefined) => {
    setFileError('')
    if (!file) return
    if (file.size > 10 * 1024 * 1024) { setFileError('参考音最大 10 MB'); return }
    try {
      set({ inlineAudio: await readAsDataUrl(file), voice: '' })
      setInlineName(file.name)
    } catch (e) {
      setFileError((e as Error).message)
    }
  }

  /** 把标签插到最后聚焦的文本框的光标处(没聚焦过就追加到末尾)。 */
  const insertTag = (tag: string) => {
    const f = focused.current
    const at = (value: string) => {
      const pos = f?.el.selectionStart ?? value.length
      return `${value.slice(0, pos)}${tag}${value.slice(pos)}`
    }
    if (draft.mode === 'dialog') {
      const i = f?.line ?? draft.lines.length - 1
      if (draft.lines[i]) setLine(i, { text: f?.line === i ? at(draft.lines[i].text) : draft.lines[i].text + tag })
    } else {
      set({ text: f && f.line === null ? at(draft.text) : draft.text + tag })
    }
  }

  const removeSpeaker = () => setDraft(d => {
    const n = d.speakerVoices.length - 1
    return { ...d, speakerVoices: d.speakerVoices.slice(0, n),
      lines: d.lines.map(l => l.speaker >= n ? { ...l, speaker: n - 1 } : l) }
  })

  const speakerLabel = (i: number) => `角色 ${i}${draft.speakerVoices[i] ? ` · ${draft.speakerVoices[i]}` : ''}`

  return (
    // 外层不是 <form>:里面的「存入音色库」自己是一个表单,表单不能嵌套。
    <div className="tts-playground">
      <div className="tts-modes" role="group" aria-label="模式">
        {MODES.map(m => (
          <button key={m.id} type="button" aria-pressed={draft.mode === m.id} onClick={() => set({ mode: m.id })}>{m.label}</button>
        ))}
        <span className="tts-hint">{mode.help}</span>
      </div>

      <div className="tts-workspace">
        <aside className="tts-panel tts-left">
          <ModelPanel model={draft.model} models={models} onModel={m => set({ model: m })} />

          {draft.mode === 'read' && (
            <section className="tts-block" aria-label="声音">
              <h3>声音</h3>
              <p className="tts-hint">模型自己的声音。想指定声音,换到「音色克隆」。</p>
            </section>
          )}

          {draft.mode === 'clone' && (
            <section className="tts-block" aria-label="声音">
              <h3>声音</h3>
              <select aria-label="音色" value={draft.voice} onChange={e => set({ voice: e.target.value })}>
                <option value="">随请求上传参考音…</option>
                {usable.map(v => <option key={v.id} value={v.name}>{v.name}({clipSummary(v)})</option>)}
              </select>
              {!draft.voice && <>
                <label className="tts-drop">
                  <Mic size={14} />
                  <span>{inlineName || '选一段参考音(最大 10 MB)'}</span>
                  <input aria-label="参考音" type="file" accept=".wav,.mp3,.flac,.ogg,audio/*"
                    onChange={e => void pickInline(e.target.files?.[0])} />
                </label>
                <textarea aria-label="参考音逐字稿" rows={2} placeholder="这段参考音里说的每一个字"
                  value={draft.inlineText} onChange={e => set({ inlineText: e.target.value })} />
                {fileError && <p className="tts-error" role="alert">{fileError}</p>}
                <p className="tts-hint">只用这一次,不会存进音色库。</p>
              </>}
            </section>
          )}

          {draft.mode === 'dialog' && (
            <section className="tts-block" aria-label="角色">
              <h3>角色 <small>{draft.speakerVoices.length} / {MAX_SPEAKERS}</small></h3>
              {draft.speakerVoices.map((name, i) => (
                <label className="tts-speaker" key={i}>
                  <span>角色 {i}</span>
                  <select aria-label={`角色 ${i} 的音色`} value={name}
                    onChange={e => set({ speakerVoices: draft.speakerVoices.map((v, j) => j === i ? e.target.value : v) })}>
                    <option value="">模型自己的声音</option>
                    {usable.map(v => <option key={v.id} value={v.name}>{v.name}</option>)}
                  </select>
                </label>
              ))}
              <div className="tts-row">
                <button type="button" disabled={draft.speakerVoices.length >= MAX_SPEAKERS}
                  onClick={() => set({ speakerVoices: [...draft.speakerVoices, ''] })}><Plus size={13} />加角色</button>
                <button type="button" disabled={draft.speakerVoices.length <= 2} onClick={removeSpeaker}>减一个</button>
              </div>
            </section>
          )}

          {library.isError
            ? <p className="tts-error" role="alert">音色库读取失败:{(library.error as Error).message}</p>
            : <VoiceLibraryPanel voices={voices} />}
        </aside>

        <div className="tts-panel tts-center">
          <section className="tts-block" aria-label="文本">
            <h3>{draft.mode === 'dialog' ? '台词' : '文本'}
              <small data-over={chars > MAX_TEXT_CHARS}>{chars} / {MAX_TEXT_CHARS}</small></h3>
            {draft.mode === 'dialog' ? <>
              {draft.lines.map((line, i) => (
                <div className="tts-line" key={i}>
                  <select aria-label={`第 ${i + 1} 句的角色`} value={line.speaker}
                    onChange={e => setLine(i, { speaker: Number(e.target.value) })}>
                    {draft.speakerVoices.map((_, s) => <option key={s} value={s}>{speakerLabel(s)}</option>)}
                  </select>
                  <input aria-label={`第 ${i + 1} 句`} value={line.text} placeholder="这一句说什么"
                    onFocus={e => { focused.current = { el: e.currentTarget, line: i } }}
                    onChange={e => setLine(i, { text: e.target.value })} />
                  <button type="button" className="tts-icon" aria-label={`删除第 ${i + 1} 句`}
                    disabled={draft.lines.length <= 1}
                    onClick={() => set({ lines: draft.lines.filter((_, j) => j !== i) })}><X size={13} /></button>
                </div>
              ))}
              <div className="tts-row">
                <button type="button" onClick={() => {
                  const prev = draft.lines[draft.lines.length - 1]?.speaker ?? 0
                  set({ lines: [...draft.lines, { speaker: (prev + 1) % draft.speakerVoices.length, text: '' }] })
                }}><Plus size={13} />加一句</button>
              </div>
              <details>
                <summary>粘贴整段剧本</summary>
                <textarea aria-label="整段剧本" rows={3} value={script} onChange={e => setScript(e.target.value)}
                  placeholder={'<|speaker:0|>你怎么才来。<|speaker:1|>路上堵车。'} />
                <button type="button" disabled={!parseScript(script).length} onClick={() => {
                  const lines = parseScript(script)
                  const need = Math.min(MAX_SPEAKERS, Math.max(2, ...lines.map(l => l.speaker + 1)))
                  setDraft(d => ({ ...d, lines, speakerVoices: Array.from({ length: Math.max(need, d.speakerVoices.length) },
                    (_, i) => d.speakerVoices[i] ?? '') }))
                  setScript('')
                }}>拆成逐句(替换上面的台词)</button>
              </details>
            </> : (
              <textarea aria-label="文本" rows={8} value={draft.text} placeholder="要读的文字"
                onFocus={e => { focused.current = { el: e.currentTarget, line: null } }}
                onChange={e => set({ text: e.target.value })} />
            )}
            <div className="tts-tags" role="group" aria-label="插入标签">
              {TAGS.map(tag => <button key={tag} type="button" onClick={() => insertTag(tag)}>{tag}</button>)}
            </div>
            <p className="tts-hint">情绪和演绎写在方括号里,是自由文本,也可以写 [压低声音] 这类描述。放在句子中间更稳。</p>
          </section>

          <section className="tts-block" aria-label="结果">
            <h3>结果</h3>
            {activity}
            {result?.audio_url ? <>
              <audio controls src={result.audio_url} aria-label="生成的音频" />
              <div className="tts-row tts-meta">
                <span>{result.duration_seconds?.toFixed(2)} 秒 · {result.sample_rate ? `${result.sample_rate / 1000} kHz` : ''} · wav</span>
                <a href={result.audio_url} download><Download size={13} />下载</a>
              </div>
            </> : !activity && <p className="tts-hint">生成的音频会出现在这里。链接 24 小时内有效。</p>}
          </section>

          <details className="tts-block">
            <summary>请求预览(实际发给服务的内容)</summary>
            <pre aria-label="请求预览">{previewRequest(serviceName, inputs)}</pre>
          </details>
        </div>

        <aside className="tts-panel tts-right">
          <section className="tts-block" aria-label="运行参数">
            <h3>运行参数</h3>
            <label className="tts-slider">温度 <output>{draft.temperature.toFixed(2)}</output>
              <input aria-label="温度" type="range" min={0.1} max={1} step={0.05} value={draft.temperature}
                onChange={e => set({ temperature: Number(e.target.value) })} />
            </label>
            <label className="tts-slider">Top P <output>{draft.topP.toFixed(2)}</output>
              <input aria-label="Top P" type="range" min={0.1} max={1} step={0.05} value={draft.topP}
                onChange={e => set({ topP: Number(e.target.value) })} />
            </label>
            <div className="tts-seed">
              <label>种子(留空 = 每次不同)
                <input aria-label="种子" inputMode="numeric" value={draft.seed}
                  onChange={e => set({ seed: e.target.value })} />
              </label>
              <button type="button" className="tts-icon" aria-label="随机种子"
                onClick={() => set({ seed: String(Math.floor(Math.random() * 2 ** 31)) })}><Dices size={14} /></button>
            </div>
            <details className="tts-advanced">
              <summary>高级</summary>
              <label className="tts-check">
                <input type="checkbox" checked={draft.singleChunk} onChange={e => set({ singleChunk: e.target.checked })} />
                整段一次生成
              </label>
              <p className="tts-hint">默认把长文本切成小块分别生成;勾上后一口气生成,语气和音色更连贯,文本长时更占显存。</p>
              <label>Top K(留空 = 30)
                <input aria-label="Top K" inputMode="numeric" value={draft.topK}
                  onChange={e => set({ topK: e.target.value })} />
              </label>
              <label>每块最多生成的帧数(留空 = 模型默认;太小会截断)
                <input aria-label="最大帧数" inputMode="numeric" value={draft.maxNewTokens}
                  onChange={e => set({ maxNewTokens: e.target.value })} />
              </label>
            </details>
            <p className="tts-hint">没有语速和单独的情绪指令:这个模型不支持,演绎都写在文本的方括号里。</p>
          </section>
          <footer>
            <button type="button" className="tts-primary" disabled={running || problems.length > 0}
              onClick={() => onRun(inputs)}>
              <Play size={14} />{running ? '正在生成…' : '生成语音'}
            </button>
            {problems.map(p => <p className="tts-hint" key={p}>{p}</p>)}
            {!loaded && !problems.length
              && <p className="tts-hint" role="status">模型还没加载,现在提交会失败。先在左侧加载。</p>}
          </footer>
        </aside>
      </div>
    </div>
  )
}
