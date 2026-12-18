// nous-tts-all-in-one 在服务页上的整条路:专用 Playground → respond-async 提交 → 轮询 → 播放结果。
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { PlaygroundTab } from './ServiceDetail'
import { endpointFor, type ServiceDetail as ServiceDetailT } from '../api/services'
import * as predictionsApi from '../api/predictions'
import type { Prediction } from '../api/predictions'

vi.mock('../api/predictions', () => ({
  createPredictionAsync: vi.fn(), getPrediction: vi.fn(), cancelPrediction: vi.fn(),
}))
vi.mock('../api/engines', () => ({
  useEngines: () => ({ data: [{ name: 'fishaudio_drama3', status: 'loaded' }], isLoading: false }),
  useLoadEngine: () => ({ mutate: vi.fn(), isPending: false }),
  useUnloadEngine: () => ({ mutate: vi.fn(), isPending: false }),
}))
vi.mock('../api/comfyTemplates', async importOriginal => ({
  ...await importOriginal<typeof import('../api/comfyTemplates')>(),
  useComfyHealth: () => ({ data: { running_render: null, queue_depth: 0 } }),
}))
vi.mock('../api/voiceLibrary', () => ({
  MAX_CLIPS_PER_VOICE: 4,
  clipAudioUrl: () => '',
  useVoiceLibrary: () => ({ data: [], isError: false }),
  useTtsComfyHosting: () => ({ data: {} }),
  useSaveClip: () => ({ mutate: vi.fn(), isPending: false, isError: false }),
  useDeleteVoice: () => ({ mutate: vi.fn(), isError: false }),
  useDeleteClip: () => ({ mutate: vi.fn(), isError: false }),
}))

const service = {
  id: 'svc-tts', name: 'nous-tts-all-in-one', type: 'workflow', status: 'active',
  source_type: 'builtin', source_id: null, source_name: 'tts_all_in_one', category: 'app',
  meter_dim: 'calls', autostart: false, workflow_id: null, workflow_name: null, snapshot_hash: null,
  snapshot_schema_version: 1, version: 1, models: [],
  created_at: new Date().toISOString(), updated_at: new Date().toISOString(),
  workflow_snapshot: { nodes: [{ id: 'tts', type: 'tts_suite' }], edges: [] },
  exposed_inputs: [{ node_id: 'tts', key: 'model', type: 'string', constraints: { enum: ['fishaudio_drama3'] } }],
  exposed_outputs: [{ node_id: 'tts', key: 'audio_url', type: 'audio' }],
} as unknown as ServiceDetailT

const prediction = (over: Partial<Prediction>): Prediction => ({
  id: '7', service: service.name, status: 'starting', input: {}, output: null, error: null,
  progress: { nodes_done: 0, nodes_total: 1 }, metrics: {},
  created_at: new Date().toISOString(), started_at: null, completed_at: null, ...over,
})

beforeEach(() => { vi.useFakeTimers() })
afterEach(() => { vi.useRealTimers(); vi.clearAllMocks() })

async function submit(text: string) {
  render(<PlaygroundTab svc={service} />)
  fireEvent.change(screen.getByRole('textbox', { name: '文本' }), { target: { value: text } })
  fireEvent.click(screen.getByRole('button', { name: '生成语音' }))
  await act(async () => { await Promise.resolve() })
}

it('submits through async predictions and plays the result', async () => {
  vi.mocked(predictionsApi.createPredictionAsync).mockResolvedValue(prediction({}))
  vi.mocked(predictionsApi.getPrediction)
    .mockResolvedValueOnce(prediction({ status: 'processing' }))
    .mockResolvedValue(prediction({
    status: 'succeeded',
    output: { outputs: { tts: { audio_url: '/files/images/a.wav?token=t', duration_seconds: 2, sample_rate: 44100 } } },
  }))
  await submit('你好。')
  expect(predictionsApi.createPredictionAsync).toHaveBeenCalledWith(
    'nous-tts-all-in-one', { mode: 'read', model: 'fishaudio_drama3', text: '你好。' })
  expect(screen.getByRole('button', { name: '正在生成…' })).toBeDisabled()
  await act(async () => { await vi.advanceTimersByTimeAsync(2000) })
  await act(async () => { await vi.advanceTimersByTimeAsync(2000) })
  expect(screen.getByLabelText('生成的音频')).toHaveAttribute('src', '/files/images/a.wav?token=t')
  expect(screen.getByRole('button', { name: '生成语音' })).not.toBeDisabled()
})

it('shows why a run failed and lets the user try again', async () => {
  vi.mocked(predictionsApi.createPredictionAsync).mockResolvedValue(prediction({}))
  vi.mocked(predictionsApi.getPrediction).mockResolvedValue(
    prediction({ status: 'failed', error: 'model_not_ready: fishaudio_drama3 没有加载' }))
  await submit('你好。')
  await act(async () => { await vi.advanceTimersByTimeAsync(2000) })
  expect(screen.getByRole('alert')).toHaveTextContent('model_not_ready')
  expect(screen.getByRole('button', { name: '生成语音' })).not.toBeDisabled()
})

it('names the predictions endpoint for a builtin service', () => {
  expect(endpointFor(service)).toBe('POST /v1/services/nous-tts-all-in-one/predictions')
})
