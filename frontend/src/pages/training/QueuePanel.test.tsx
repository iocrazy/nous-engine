import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { Run } from './api'
import { moved } from './queueOrder'

const apiFetchMock = vi.fn()
vi.mock('../../api/client', () => ({ apiFetch: (...args: unknown[]) => apiFetchMock(...args) }))
const { default: QueuePanel } = await import('./QueuePanel')

const A = 'a'.repeat(32), B = 'b'.repeat(32), C = 'c'.repeat(32)
const runs = [A, B, C].map((id, index) => ({ id, name: `任务${index + 1}`, status: 'queued' }) as Run)

function show(onSelect = vi.fn()) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><QueuePanel viewing runs={runs} jobId={B} onSelect={onSelect} /></QueryClientProvider>)
  return onSelect
}

afterEach(() => { cleanup(); apiFetchMock.mockReset() })

describe('moved', () => {
  it('swaps with the neighbour and leaves the ends alone', () => {
    expect(moved([A, B, C], 1, -1)).toEqual([B, A, C])
    expect(moved([A, B, C], 1, 1)).toEqual([A, C, B])
    expect(moved([A, B, C], 0, -1)).toEqual([A, B, C])
    expect(moved([A, B, C], 2, 1)).toEqual([A, B, C])
  })
})

describe('QueuePanel', () => {
  it('lists the queue in order and moves a run up with the whole new order', async () => {
    const calls: unknown[] = []
    apiFetchMock.mockImplementation(async (url: string, init?: { method?: string; body?: string }) => {
      if (init?.method) { calls.push([url, init.method, init.body && JSON.parse(init.body)]); return { paused: false, order: [A, C, B] } }
      return { paused: false, order: [A, B, C] }
    })
    const onSelect = show()
    expect(await screen.findByText('排队 3')).toBeTruthy()
    expect(screen.getAllByRole('listitem').map(item => item.textContent)).toEqual(['任务1↑↓', '任务2↑↓', '任务3↑↓'])
    expect((screen.getByRole('button', { name: '上移 任务1' }) as HTMLButtonElement).disabled).toBe(true)
    expect((screen.getByRole('button', { name: '下移 任务3' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: '上移 任务3' }))
    await waitFor(() => expect(calls).toEqual([['/api/v1/training/queue/order', 'PUT', { ids: [A, C, B] }]]))
    await waitFor(() => expect(screen.getAllByRole('listitem')[1].textContent).toBe('任务3↑↓'))
    fireEvent.click(screen.getByText('任务1'))
    expect(onSelect).toHaveBeenCalledWith(A)
  })

  it('pauses and resumes the queue', async () => {
    let paused = false
    apiFetchMock.mockImplementation(async (url: string, init?: { method?: string }) => {
      if (init?.method === 'POST') paused = url.endsWith('/pause')
      return { paused, order: [] }
    })
    show()
    fireEvent.click(await screen.findByRole('button', { name: '暂停队列' }))
    expect(await screen.findByText('已暂停')).toBeTruthy()
    expect(screen.getByText(/排队的不会开始/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: '继续队列' }))
    await waitFor(() => expect(screen.queryByText('已暂停')).toBeNull())
  })

  it('shows the conflict when the queue changed meanwhile', async () => {
    apiFetchMock.mockImplementation(async (_url: string, init?: { method?: string }) => {
      if (init?.method) throw new Error('队列已变化，请刷新后重新排序')
      return { paused: false, order: [A, B] }
    })
    show()
    fireEvent.click(await screen.findByRole('button', { name: '下移 任务1' }))
    expect(await screen.findByRole('alert')).toHaveProperty('textContent', '队列已变化，请刷新后重新排序')
  })
})
