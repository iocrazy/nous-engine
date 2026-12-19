import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import type { Hardware, Run, RunDetail } from './api'

const apiFetchMock = vi.fn()
vi.mock('../../api/client', () => ({ apiFetch: (...args: unknown[]) => apiFetchMock(...args) }))

const { default: PreviewTab } = await import('./PreviewTab')
const { default: HardwarePanel } = await import('./HardwarePanel')
const { default: RunsTab } = await import('./RunsTab')

const TRAINING = 'a'.repeat(32)
const TEST = 'b'.repeat(32)

function run(id: string, extra: Partial<Run> = {}): Run {
  return {
    id, name: id.slice(0, 4), status: 'completed', total_steps: 10, error: null, started_at: null, finished_at: null,
    kind: 'training', checkpoint: null, prompt: null, seed: null, published: null, source_run: null, mode: 'image',
    groups: [], rank: 32, resume: null, samples_run: null, dataset_id: 'd'.repeat(32), notes: null, optimizer: 'adamw',
    trigger: null, keep_checkpoints: null, ...extra,
  }
}
const training = run(TRAINING, { name: '猫猫风格' })
// A retried test run: its source_run is the earlier test run, never a training.
const test = run(TEST, {
  name: '对比一下', kind: 'test', dataset_id: null, total_steps: 2, rank: null, optimizer: null, prompt: 'a cat',
  seed: 7, source_run: 'c'.repeat(32), loras: [{ run: TRAINING, checkpoint: 'epoch-0.safetensors', strength: 0.6 },
    { file: 'qwen2.1/style.safetensors', strength: 1 }],
})

function wrap(children: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>
}

afterEach(() => {
  cleanup()
  apiFetchMock.mockReset()
  vi.useRealTimers()
})

describe('PreviewTab', () => {
  it('submits a grid as one job and shows it as a labelled table', async () => {
    const GRID = 'e'.repeat(32)
    const trainingDetail: RunDetail = { ...training, step: 10, log: '', artifacts: ['epoch-0.safetensors', 'epoch-1.safetensors'], loss: [] }
    const gridRun = run(GRID, {
      name: '猫猫风格 · 网格对比', kind: 'samples', grid: true, source_run: TRAINING, seed: 42, total_steps: 6,
      prompts: ['一只猫', '一座灯塔'], checkpoints: ['epoch-1.safetensors'],
      columns: [{ stem: 'epoch-1-s0', checkpoint: 'epoch-1.safetensors', strength: 0.5 },
        { stem: 'epoch-1-s1', checkpoint: 'epoch-1.safetensors', strength: 1 }],
    })
    const posted: unknown[] = []
    let created = false
    apiFetchMock.mockImplementation(async (url: string, init?: { method?: string; body?: string }) => {
      if (init?.method === 'POST') { posted.push([url, JSON.parse(init.body ?? '{}')]); created = true; return gridRun }
      if (url.endsWith('/runs')) return created ? [gridRun, training] : [training]
      if (url.endsWith('/loras')) return { root_configured: false, items: [] }
      if (url.endsWith(`/runs/${TRAINING}`)) return trainingDetail
      if (url.endsWith(`/runs/${GRID}`)) return { ...gridRun, step: 6, log: '', artifacts: [], loss: [] }
      throw new Error('unexpected ' + url)
    })
    const setJobId = vi.fn()
    const { rerender } = render(wrap(<PreviewTab active viewing jobId="" setJobId={setJobId} setStatus={() => {}} divider={50}
      setDivider={() => {}} pair={null} onPick={() => {}} onError={() => {}} />))
    fireEvent.click(await screen.findByRole('radio', { name: '网格对比' }))
    expect(screen.queryByRole('radio', { name: 'LoRA 库' })).toBeNull()
    fireEvent.change(screen.getByLabelText(/强度\(逗号分开/), { target: { value: '0.5, 1' } })
    fireEvent.change(screen.getByLabelText(/提示词\(每行一条/), { target: { value: '一只猫\n一座灯塔' } })
    expect(await screen.findByText('2 条提示词 × (底模 + 2 列) = 6 张,一个任务')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: '生成网格' }))
    await waitFor(() => expect(setJobId).toHaveBeenCalledWith(GRID))
    expect(posted).toEqual([[`/api/v1/training/runs/${TRAINING}/grid`, {
      checkpoints: ['epoch-1.safetensors'], strengths: [0.5, 1], prompts: ['一只猫', '一座灯塔'], seed: 42, size: 768, steps: 25,
    }]])

    rerender(wrap(<PreviewTab active viewing jobId={GRID} setJobId={setJobId} setStatus={() => {}} divider={50}
      setDivider={() => {}} pair={null} onPick={() => {}} onError={() => {}} />))
    expect(await screen.findByRole('columnheader', { name: 'epoch-1 ×0.5' })).toBeTruthy()
    expect(screen.getByRole('columnheader', { name: 'epoch-1 ×1' })).toBeTruthy()
    fireEvent.click(screen.getByAltText('epoch-1 ×0.5 2'))
    expect(screen.getByAltText('底模样图').getAttribute('src')).toBe(`/api/v1/training/runs/${GRID}/samples/base-p1.png`)
    expect(screen.getByAltText('epoch-1 ×0.5 样图').getAttribute('src')).toBe(`/api/v1/training/runs/${GRID}/samples/epoch-1-s0-p1.png`)
  })

  it('shows a LoRA test from the album with its LoRAs and says when the LoRA library is not configured', async () => {
    const testDetail: RunDetail = { ...test, step: 2, log: '', artifacts: [], loss: [] }
    const trainingDetail: RunDetail = { ...training, step: 10, log: '', artifacts: ['epoch-0.safetensors'], loss: [] }
    apiFetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith('/runs')) return [test, training]
      if (url.endsWith('/loras')) return { root_configured: false, items: [] }
      if (url.endsWith(`/runs/${TEST}`)) return testDetail
      if (url.endsWith(`/runs/${TRAINING}`)) return trainingDetail
      throw new Error('unexpected ' + url)
    })
    const setJobId = vi.fn()
    render(wrap(<PreviewTab active viewing jobId={TEST} setJobId={setJobId} setStatus={() => {}} divider={50}
      setDivider={() => {}} pair={null} onPick={() => {}} onError={() => {}} />))
    expect(await screen.findByText('猫猫风格 · epoch-0 × 0.6')).toBeTruthy()
    expect(screen.getByText('qwen2.1/style.safetensors × 1')).toBeTruthy()
    expect(screen.getByAltText('LoRA 样图').getAttribute('src')).toBe(`/api/v1/training/runs/${TEST}/preview/lora`)
    // The newest checkpoint of the finished training is ticked; the prompt is still missing.
    expect((await screen.findByLabelText('epoch-0') as HTMLInputElement).checked).toBe(true)
    expect(screen.getByText('提示词未填写')).toBeTruthy()

    fireEvent.click(screen.getByRole('radio', { name: 'LoRA 库' }))
    expect(await screen.findByText('尚未配置 ComfyUI 的 LoRA 根目录')).toBeTruthy()
  })
})

describe('RunsTab with a test run', () => {
  it('labels it LoRA 测试 and offers no training actions', async () => {
    const detail: RunDetail = { ...test, status: 'failed', error: '第 1 个 LoRA 不存在', step: 0, log: '', artifacts: [], loss: [] }
    apiFetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith('/runs')) return [{ ...test, status: 'failed' }, training]
      if (url.endsWith(`/runs/${TEST}`)) return detail
      if (url.endsWith(`/runs/${TEST}/config`)) return { spec: { kind: 'test' }, arguments: null }
      if (url.endsWith('/hardware')) return { gpu: null, cpu: { load_1m: 0.5, cores: 8 }, memory: null }
      throw new Error('unexpected ' + url)
    })
    render(wrap(<RunsTab active viewing jobId={TEST} setJobId={() => {}} setTab={() => {}} setStatus={() => {}}
      onPick={() => {}} onOpenSample={() => {}} onError={() => {}} />))
    expect(await screen.findByText('第 1 个 LoRA 不存在')).toBeTruthy()
    expect(screen.getAllByText('LoRA 测试').length).toBeGreaterThan(0)
    expect(screen.getByRole('button', { name: '重新测试' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: '使用原快照重试' })).toBeNull()
    expect(screen.queryByRole('button', { name: '取消训练' })).toBeNull()
    expect(await screen.findByText('该任务不经过训练器')).toBeTruthy()
  })
})

describe('RunsTab with samples rendered during training', () => {
  function mount(live: NonNullable<Run['live_samples']>, onOpenSample = vi.fn()) {
    const detail: RunDetail = { ...training, status: 'running', live_samples: live, step: 3, log: '', artifacts: [], loss: [] }
    apiFetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith('/runs')) return [detail]
      if (url.endsWith(`/runs/${TRAINING}`)) return detail
      if (url.endsWith(`/runs/${TRAINING}/config`)) return { spec: {}, arguments: null }
      if (url.endsWith('/hardware')) return { gpu: null, cpu: { load_1m: 0.5, cores: 8 }, memory: null }
      throw new Error('unexpected ' + url)
    })
    render(wrap(<RunsTab active viewing jobId={TRAINING} setJobId={() => {}} setTab={() => {}} setStatus={() => {}}
      onPick={() => {}} onOpenSample={onOpenSample} onError={() => {}} />))
    return onOpenSample
  }

  it('requests only the images the backend reports and marks a gap before a later image 未生成', async () => {
    // step-1's render failed; step-2's first image is written.
    const onOpen = mount({ prompts: ['a cat', 'a dog'], stems: ['base', 'step-1', 'step-2', 'step-3'], done: 3,
      present: ['base-p0.png', 'base-p1.png', 'step-2-p0.png'] })
    const later = await screen.findByAltText('step-2 1')
    expect(later.getAttribute('src')).toBe(`/api/v1/training/runs/${TRAINING}/samples/step-2-p0.png`)
    expect(screen.getByLabelText('step-1 1(未生成)')).toBeTruthy()
    expect(screen.getByLabelText('step-1 2(未生成)')).toBeTruthy()
    expect(screen.getByLabelText('step-2 2(等待生成)')).toBeTruthy()
    expect(screen.getByLabelText('step-3 1(等待生成)')).toBeTruthy()
    expect(screen.queryByAltText('step-1 1')).toBeNull()
    // A failed load of a written file is retried once with a cache-buster and never turns 未生成.
    fireEvent.error(later)
    expect(screen.getByAltText('step-2 1').getAttribute('src')).toContain('step-2-p0.png?retry=1')
    fireEvent.error(screen.getByAltText('step-2 1'))
    expect(screen.getByAltText('step-2 1')).toBeTruthy()
    fireEvent.click(screen.getByAltText('step-2 1'))
    expect(onOpen).toHaveBeenCalledWith({
      samplesRun: TRAINING, source: TRAINING, checkpoint: 'step-2.safetensors', index: 0, prompt: 'a cat',
    })
  })

  it('offers no comparison when the base image of that prompt is missing', async () => {
    const onOpen = mount({ prompts: ['a cat'], stems: ['base', 'step-1'], done: 1, present: ['step-1-p0.png'] })
    const image = await screen.findByAltText('step-1 1')
    expect(screen.getByLabelText('底模 1(未生成)')).toBeTruthy()
    fireEvent.click(image)
    expect(onOpen).not.toHaveBeenCalled()
  })

  it('shows no base column for a resumed run and offers no comparison', async () => {
    const onOpen = mount({ prompts: ['a cat'], stems: ['step-1', 'step-2'], done: 1, present: ['step-1-p0.png'] })
    const image = await screen.findByAltText('step-1 1')
    expect(image.getAttribute('src')).toBe(`/api/v1/training/runs/${TRAINING}/samples/step-1-p0.png`)
    expect(screen.queryByText('底模')).toBeNull()
    expect(screen.getByText('续训任务没有底模样图,不能对比')).toBeTruthy()
    expect(screen.getByLabelText('step-2 1(等待生成)')).toBeTruthy()
    fireEvent.click(image)
    expect(onOpen).not.toHaveBeenCalled()
  })
})

describe('HardwarePanel', () => {
  it('keeps the last GPU reading while a later read reports none', async () => {
    const readings: Hardware[] = [
      { gpu: { name: 'RTX PRO 6000', temperature_c: 50, utilization_percent: 90, power_w: 300, power_limit_w: 600,
        fan_percent: 40, memory_used_mib: 40960, memory_total_mib: 97887 },
      cpu: { load_1m: 3.25, cores: 48 }, memory: { used_mib: 65536, total_mib: 262144 } },
      { gpu: null, cpu: { load_1m: 3.5, cores: 48 }, memory: null },
    ]
    let call = 0
    apiFetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith('/runs')) return []
      return readings[Math.min(call++, 1)]
    })
    vi.useFakeTimers({ shouldAdvanceTime: true })
    render(wrap(<HardwarePanel active />))
    expect(await screen.findByText('RTX PRO 6000')).toBeTruthy()
    expect(screen.getByText('300 W / 600 W')).toBeTruthy()
    await act(async () => { await vi.advanceTimersByTimeAsync(10_500) })
    await waitFor(() => expect(screen.getByText('3.50 / 48 核')).toBeTruthy())
    expect(screen.getByText('RTX PRO 6000')).toBeTruthy()
    expect(screen.getByText('50 °C')).toBeTruthy()
  })
})
