import { fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import TtsPlayground from './TtsPlayground'

const load = vi.fn()
const save = vi.fn()
const removeVoice = vi.fn()
let engineStatus = 'loaded'
let statusDetail: string | null = null
let comfy: Record<string, unknown> = { running_render: null, queue_depth: 0 }
let comfyHosted = false
let voices = [
  { id: '1', name: '主播', description: '', tags: [], clips: [{ id: 'c1', text: '参考句', mime: 'audio/wav', size_bytes: 9, seconds: 4 }] },
  { id: '2', name: '空的', description: '', tags: [], clips: [] },
]

vi.mock('../../api/engines', () => ({
  useEngines: () => ({ data: [{ name: 'fishaudio_drama3', status: engineStatus, status_detail: statusDetail }], isLoading: false }),
  useLoadEngine: () => ({ mutate: load, isPending: false }),
  useUnloadEngine: () => ({ mutate: vi.fn(), isPending: false }),
}))
vi.mock('../../api/comfyTemplates', () => ({ useComfyHealth: () => ({ data: comfy }) }))
vi.mock('../../api/voiceLibrary', () => ({
  MAX_CLIPS_PER_VOICE: 4,
  clipAudioUrl: (v: string, c: string) => `/clip/${v}/${c}`,
  useVoiceLibrary: () => ({ data: voices, isError: false }),
  useTtsComfyHosting: () => ({ data: { fishaudio_drama3: comfyHosted } }),
  useSaveClip: () => ({ mutate: save, isPending: false, isError: false }),
  useDeleteVoice: () => ({ mutate: removeVoice, isError: false }),
  useDeleteClip: () => ({ mutate: vi.fn(), isError: false }),
}))

beforeEach(() => {
  engineStatus = 'loaded'
  statusDetail = null
  comfy = { running_render: null, queue_depth: 0 }
  comfyHosted = false
  vi.clearAllMocks()
})

function show(props: Partial<Parameters<typeof TtsPlayground>[0]> = {}) {
  const onRun = vi.fn()
  render(<TtsPlayground serviceName="nous-tts-all-in-one" models={['fishaudio_drama3']}
    running={false} onRun={onRun} {...props} />)
  return onRun
}

it('runs read mode with just the text', () => {
  const onRun = show()
  const run = screen.getByRole('button', { name: '生成语音' })
  expect(run).toBeDisabled()
  fireEvent.change(screen.getByRole('textbox', { name: '文本' }), { target: { value: '你好。' } })
  fireEvent.click(run)
  expect(onRun).toHaveBeenCalledWith({ mode: 'read', model: 'fishaudio_drama3', text: '你好。' })
})

it('clone mode offers only voices that have clips', () => {
  const onRun = show()
  fireEvent.click(screen.getByRole('button', { name: '音色克隆' }))
  fireEvent.change(screen.getByRole('textbox', { name: '文本' }), { target: { value: '你好' } })
  expect(screen.getByText('选一个音色,或上传一段参考音')).toBeInTheDocument()
  const select = screen.getByRole('combobox', { name: '音色' })
  expect(within(select).queryByRole('option', { name: /空的/ })).toBeNull()
  fireEvent.change(select, { target: { value: '主播' } })
  expect(screen.queryByLabelText('参考音逐字稿')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: '生成语音' }))
  expect(onRun).toHaveBeenCalledWith(expect.objectContaining({ mode: 'clone', voice: '主播' }))
})

it('dialog mode builds tagged text and per-speaker voices', () => {
  const onRun = show()
  fireEvent.click(screen.getByRole('button', { name: '多角色对白' }))
  fireEvent.change(screen.getByRole('textbox', { name: '第 1 句' }), { target: { value: '你来了' } })
  fireEvent.change(screen.getByRole('textbox', { name: '第 2 句' }), { target: { value: '嗯' } })
  fireEvent.change(screen.getByRole('combobox', { name: '角色 1 的音色' }), { target: { value: '主播' } })
  fireEvent.click(screen.getByRole('button', { name: '生成语音' }))
  expect(onRun).toHaveBeenCalledWith({ mode: 'dialog', model: 'fishaudio_drama3',
    text: '<|speaker:0|>你来了<|speaker:1|>嗯', voices: ',主播' })
})

it('a pasted script replaces the lines and adds the speakers it needs', () => {
  show()
  fireEvent.click(screen.getByRole('button', { name: '多角色对白' }))
  fireEvent.change(screen.getByRole('textbox', { name: '整段剧本' }),
    { target: { value: '<|speaker:0|>甲<|speaker:2|>丙' } })
  fireEvent.click(screen.getByRole('button', { name: /拆成逐句/ }))
  expect(screen.getByRole('textbox', { name: '第 2 句' })).toHaveValue('丙')
  expect(screen.getByRole('combobox', { name: '角色 2 的音色' })).toBeInTheDocument()
})

it('inserts a tag into the text', () => {
  show()
  fireEvent.change(screen.getByRole('textbox', { name: '文本' }), { target: { value: '好吧' } })
  fireEvent.click(screen.getByRole('button', { name: '[sighs]' }))
  expect(screen.getByRole('textbox', { name: '文本' })).toHaveValue('好吧[sighs]')
})

it('warns that an unloaded model will fail and lets the user load it', () => {
  engineStatus = 'unloaded'
  show()
  fireEvent.change(screen.getByRole('textbox', { name: '文本' }), { target: { value: '你好' } })
  expect(screen.getByText(/模型还没加载/)).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '加载模型' }))
  expect(load).toHaveBeenCalledWith('fishaudio_drama3')
})

it('says ComfyUI takes the request when the engine copy is not loaded but the node is installed', () => {
  engineStatus = 'unloaded'
  comfyHosted = true
  const onRun = show()
  expect(screen.getByText('由 ComfyUI 托管')).toBeInTheDocument()
  expect(screen.getByText(/请求交给 ComfyUI/)).toBeInTheDocument()
  fireEvent.change(screen.getByRole('textbox', { name: '文本' }), { target: { value: '你好' } })
  expect(screen.queryByText(/模型还没加载/)).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: /生成语音/ }))
  expect(onRun).toHaveBeenCalled()
  // 仍然可以改成引擎独占加载。
  fireEvent.click(screen.getByRole('button', { name: '改由引擎加载' }))
  expect(load).toHaveBeenCalledWith('fishaudio_drama3')
})

it('says why the model left GPU 1', () => {
  engineStatus = 'unloaded'
  statusDetail = '为 ComfyUI 渲染让出 GPU 1 · 14:02'
  show()
  expect(screen.getByText('为 ComfyUI 渲染让出 GPU 1 · 14:02')).toBeInTheDocument()
  expect(screen.queryByRole('alert')).not.toBeInTheDocument()
})

it('says a load is waiting for ComfyUI to finish rendering', () => {
  engineStatus = 'loading'
  statusDetail = '等待 ComfyUI 渲染结束(已等 12 秒)'
  comfy = { running_render: { task_id: 1, held_seconds: 3 }, queue_depth: 0 }
  show()
  expect(screen.getByText('等待 ComfyUI 渲染结束(已等 12 秒)')).toBeInTheDocument()
  expect(screen.queryByText('ComfyUI 正在出图,现在加载会等它渲染完再开始。')).not.toBeInTheDocument()
})

it.each([
  ['Starting...', '启动中…'],
  ['Applying launch parameters...', '正在应用启动参数…'],
])('shows the load phase %s in Chinese', (detail, chinese) => {
  engineStatus = 'loading'
  statusDetail = detail
  show()
  expect(screen.queryByText(detail)).not.toBeInTheDocument()
  expect(screen.getByText(chinese)).toBeInTheDocument()
})

it.each(['Loading model...', '加载中'])(
  'says 加载中… once for the phase %s (the badge already says it)', detail => {
    engineStatus = 'loading'
    statusDetail = detail
    show()
    expect(screen.queryByText(detail)).not.toBeInTheDocument()
    expect(screen.getAllByText('加载中…')).toHaveLength(1)
  })

it('shows only the wait reason while a load waits, not the rendering hint as well', () => {
  engineStatus = 'loading'
  statusDetail = '等待 GPU 1 上另一个模型加载完(已等 5 秒)'
  comfy = { running_render: { task_id: 1, held_seconds: 3 }, queue_depth: 1 }
  show()
  expect(screen.getByText('等待 GPU 1 上另一个模型加载完(已等 5 秒)')).toBeInTheDocument()
  expect(screen.queryByText(/ComfyUI 正在出图/)).not.toBeInTheDocument()
})

it('still shows a load failure as an alert', () => {
  engineStatus = 'failed'
  statusDetail = '等 ComfyUI 渲染结束超过 600 秒,没有加载'
  show()
  expect(screen.getByRole('alert')).toHaveTextContent('等 ComfyUI 渲染结束超过 600 秒,没有加载')
})

it('tells the user ComfyUI gives way on its own when the engine loads its copy', () => {
  engineStatus = 'unloaded'
  comfyHosted = true
  show()
  expect(screen.getByText(/ComfyUI 会先自动让出显存/)).toBeInTheDocument()
})

it('shows the engine copy as loaded even when ComfyUI could also take it', () => {
  comfyHosted = true
  show()
  expect(screen.getByText('已加载')).toBeInTheDocument()
  expect(screen.queryByText('由 ComfyUI 托管')).not.toBeInTheDocument()
})

it('lets the user load while ComfyUI is rendering and says the load waits for it', () => {
  engineStatus = 'unloaded'
  comfy = { running_render: { task_id: 1, held_seconds: 3 }, queue_depth: 0 }
  show()
  const button = screen.getByRole('button', { name: '加载模型' })
  expect(button).toBeEnabled()
  expect(screen.getByText('ComfyUI 正在出图,现在加载会等它渲染完再开始。')).toBeInTheDocument()
  fireEvent.click(button)
  expect(load).toHaveBeenCalledWith('fishaudio_drama3')
})

it('saves a clip as a new voice only when name, file and transcript are all given', () => {
  show()
  const form = within(screen.getByRole('form', { name: '存入音色库' }))
  const submit = form.getByRole('button', { name: /存入音色库/ })
  expect(submit).toBeDisabled()
  const file = new File(['x'], 'a.wav', { type: 'audio/wav' })
  fireEvent.change(form.getByLabelText('音色名'), { target: { value: '旁白' } })
  fireEvent.change(form.getByLabelText('参考音文件'), { target: { files: [file] } })
  expect(submit).toBeDisabled()
  fireEvent.change(form.getByLabelText('参考音的逐字稿'), { target: { value: '稿' } })
  fireEvent.click(submit)
  expect(save).toHaveBeenCalledWith({ voiceId: undefined, name: '旁白', file, text: '稿' }, expect.anything())
})

it('asks before deleting a voice', () => {
  const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true)
  show()
  fireEvent.click(screen.getByRole('button', { name: '删除音色 主播' }))
  expect(removeVoice).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: '删除音色 主播' }))
  expect(removeVoice).toHaveBeenCalledWith('1')
  confirm.mockRestore()
})

it('shows the result with its length and a download link', () => {
  show({ result: { audio_url: '/files/images/x.wav?token=t', duration_seconds: 5.853, sample_rate: 44100 } })
  expect(screen.getByLabelText('生成的音频')).toHaveAttribute('src', '/files/images/x.wav?token=t')
  expect(screen.getByText('5.85 秒 · 44.1 kHz · wav')).toBeInTheDocument()
  expect(screen.getByRole('link', { name: /下载/ })).toHaveAttribute('href', '/files/images/x.wav?token=t')
})

it('sends the advanced options once they are set', () => {
  const onRun = vi.fn()
  render(<TtsPlayground serviceName="nous-tts-all-in-one" models={['fishaudio_drama3']} running={false} onRun={onRun} />)
  fireEvent.change(screen.getByRole('textbox', { name: '文本' }), { target: { value: '你好。' } })
  fireEvent.click(screen.getByRole('checkbox', { name: '整段一次生成' }))
  fireEvent.change(screen.getByRole('textbox', { name: 'Top K' }), { target: { value: '50' } })
  fireEvent.click(screen.getByRole('button', { name: '生成语音' }))
  expect(onRun).toHaveBeenCalledWith({ mode: 'read', model: 'fishaudio_drama3', text: '你好。', single_chunk: true, top_k: 50 })
})
