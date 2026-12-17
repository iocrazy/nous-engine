import type { ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import { ACTIVE, ROOT, RUN_STATUS, useReportError, type Run, type RunDetail } from './api'

type Props = {
  active: boolean
  jobId: string
  setJobId: (id: string) => void
  setStatus: (status: string) => void
  onError: (error: Error | null) => void
  /** Error from the owning tab's own mutations, reported together with the job queries'. */
  error?: Error | null
  onSelect?: () => void
  children: (run: RunDetail) => ReactNode
}

/** The job list and run header shared by the 训练记录 and 效果预览 tabs. */
export default function JobShell({ active, jobId, setJobId, setStatus, onError, error, onSelect, children }: Props) {
  const jobs = useQuery({
    queryKey: ['training', 'runs'], enabled: active,
    queryFn: ({ signal }) => apiFetch<Run[]>(ROOT + '/runs', { signal }), refetchInterval: active ? 4000 : false,
  })
  const job = useQuery({
    queryKey: ['training', 'run', jobId], enabled: active && Boolean(jobId),
    queryFn: ({ signal }) => apiFetch<RunDetail>(ROOT + '/runs/' + jobId, { signal }),
    refetchInterval: active ? (query) => ACTIVE.includes(query.state.data?.status ?? 'queued') ? 2000 : false : false,
  })
  useReportError(onError, jobs.error || job.error || error)
  const run = job.data
  if (!active) return null

  return (
    <div className="training-jobs">
      <aside className="training-panel">
        <h2>训练任务</h2>
        {jobs.data?.map(item => <button key={item.id} aria-pressed={jobId === item.id}
          onClick={() => { setJobId(item.id); onSelect?.(); setStatus('') }}>{item.name} · {RUN_STATUS[item.status] ?? item.status}</button>)}
        {!jobs.data?.length && !jobs.isLoading && <p>暂无训练任务</p>}
      </aside>
      {run && (
        <section className="training-panel">
          <h2>{run.name}</h2>
          <p>{RUN_STATUS[run.status] ?? run.status} · {run.step} / {run.total_steps} 步</p>
          <progress aria-label="训练进度" max={run.total_steps} value={Math.min(run.step, run.total_steps)} />
          {run.error && <p role="alert">{run.error}</p>}
          {run.started_at && <p>开始于 {new Date(run.started_at).toLocaleString()}</p>}
          {children(run)}
        </section>
      )}
    </div>
  )
}
