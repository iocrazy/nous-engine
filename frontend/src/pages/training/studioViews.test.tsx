import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import type { Hardware, Run, RunDetail } from './api'

const apiFetchMock = vi.fn()
vi.mock('../../api/client', () => ({ apiFetch: (...args: unknown[]) => apiFetchMock(...args) }))

const { default: TesterTab } = await import('./TesterTab')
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

describe('TesterTab', () => {
  it('lists test runs with their LoRAs and says when the LoRA library is not configured', async () => {
    apiFetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith('/runs')) return [test, training]
      if (url.endsWith('/loras')) return { root_configured: false, items: [] }
      throw new Error('unexpected ' + url)
    })
    render(wrap(<TesterTab active onError={() => {}} />))
    fireEvent.click(await screen.findByRole('button', { name: /对比一下/ }))
    expect(screen.getByText('猫猫风格 · epoch-0 × 0.6')).toBeTruthy()
    expect(screen.getByText('qwen2.1/style.safetensors × 1')).toBeTruthy()
    expect(screen.getByAltText('LoRA 样图').getAttribute('src')).toBe(`/api/v1/training/runs/${TEST}/preview/lora`)
    expect(screen.getByText('至少选择一个 LoRA')).toBeTruthy()

    fireEvent.click(screen.getByLabelText('LoRA 库'))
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
