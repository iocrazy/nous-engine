import { useMutation, useQueryClient } from '@tanstack/react-query'
import { request, useQueue, type Queue, type Run } from './api'
import { moved } from './queueOrder'

type Props = {
  viewing: boolean
  runs: Run[]
  jobId: string
  onSelect: (id: string) => void
}

/**
 * The waiting runs in the order they will start, with 暂停 / 继续 for the whole queue and ↑ ↓ to reorder.
 * Pausing never stops the run that is already going: it only keeps queued runs from starting.
 */
export default function QueuePanel({ viewing, runs, jobId, onSelect }: Props) {
  const client = useQueryClient()
  const queue = useQueue(viewing, viewing ? 4000 : false)
  const settle = (data: Queue) => {
    client.setQueryData(['training', 'queue'], data)
    void client.invalidateQueries({ queryKey: ['training', 'runs'] })
  }
  const toggle = useMutation({
    mutationFn: (pause: boolean) => request<Queue>(pause ? '/queue/pause' : '/queue/resume', 'POST'),
    onSuccess: settle,
  })
  const reorder = useMutation({
    mutationFn: (ids: string[]) => request<Queue>('/queue/order', 'PUT', { ids }),
    onSuccess: settle,
    // 409: the queue moved on (a run started, was cancelled or added); show the fresh order.
    onError: () => void client.invalidateQueries({ queryKey: ['training', 'queue'] }),
  })
  const data = queue.data
  if (!data) return null
  const byId = new Map(runs.map(run => [run.id, run]))
  const busy = toggle.isPending || reorder.isPending
  const error = toggle.error ?? reorder.error

  return (
    <section className="training-queue-panel" aria-label="排队">
      <div className="training-queue-head">
        <strong>排队 {data.order.length}</strong>
        {data.paused && <span className="training-badge">已暂停</span>}
        <button type="button" disabled={busy} onClick={() => toggle.mutate(!data.paused)}
          title={data.paused ? '排队的任务会按顺序开始' : '正在跑的任务会跑完,排队的不再开始'}>
          {data.paused ? '继续队列' : '暂停队列'}</button>
      </div>
      {data.paused && <small className="training-hint">队列已暂停:正在跑的任务会跑完,排队的不会开始。</small>}
      {data.order.length > 0 && (
        <ol>
          {data.order.map((id, index) => (
            <li key={id} aria-current={id === jobId || undefined}>
              <button type="button" className="training-queue-name" onClick={() => onSelect(id)}>
                {byId.get(id)?.name ?? id.slice(0, 8)}</button>
              <button type="button" aria-label={`上移 ${byId.get(id)?.name ?? ''}`} disabled={busy || index === 0}
                onClick={() => reorder.mutate(moved(data.order, index, -1))}>↑</button>
              <button type="button" aria-label={`下移 ${byId.get(id)?.name ?? ''}`}
                disabled={busy || index === data.order.length - 1}
                onClick={() => reorder.mutate(moved(data.order, index, 1))}>↓</button>
            </li>
          ))}
        </ol>
      )}
      {error && <small role="alert" className="training-error">{error.message}</small>}
    </section>
  )
}
