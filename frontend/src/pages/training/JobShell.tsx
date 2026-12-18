import type { ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import { ACTIVE, ROOT, RUN_STATUS, useReportError, type Run, type RunDetail } from './api'
import { runModeBadge } from './runMode'
import { isNotice } from './samples'

type Props = {
  active: boolean
  /** Runs or Preview tab is showing: the old page's single `viewingJobs` gate for queries and polling. */
  viewing: boolean
  jobId: string
  setJobId: (id: string) => void
  setStatus: (status: string) => void
  onError: (error: Error | null) => void
  /** Error from the owning tab's own mutations, reported together with the job queries'. */
  error?: Error | null
  onSelect?: () => void
  /** Mark each job row with its training mode (文生图 / 编辑). */
  showMode?: boolean
  /** `runs` is the loaded job list, e.g. to find a preview's source training run. */
  children: (run: RunDetail, runs: Run[]) => ReactNode
}

/** The job list and run header shared by the 训练记录 and 效果预览 tabs. */
export default function JobShell({
  active, viewing, jobId, setJobId, setStatus, onError, error, onSelect, showMode = false, children,
}: Props) {
  const jobs = useQuery({
    queryKey: ['training', 'runs'], enabled: viewing,
    queryFn: ({ signal }) => apiFetch<Run[]>(ROOT + '/runs', { signal }), refetchInterval: viewing ? 4000 : false,
  })
  const job = useQuery({
    queryKey: ['training', 'run', jobId], enabled: viewing && Boolean(jobId),
    queryFn: ({ signal }) => apiFetch<RunDetail>(ROOT + '/runs/' + jobId, { signal }),
    refetchInterval: viewing ? (query) => ACTIVE.includes(query.state.data?.status ?? 'queued') ? 2000 : false : false,
  })
  useReportError(onError, jobs.error || job.error || error)
  const run = job.data
  if (!active) return null

  return (
    <div className="training-jobs">
      <aside className="training-panel">
        <h2>训练任务</h2>
        {jobs.data?.map(item => {
          // A test run is never a training: label it even where modes are not shown.
          const badge = showMode || item.kind === 'test' ? runModeBadge(item, jobs.data) : null
          return <button key={item.id} aria-pressed={jobId === item.id}
            onClick={() => { setJobId(item.id); onSelect?.(); setStatus('') }}>
            {badge && <><small className="training-badge">{badge}</small>{' '}</>}{item.name} · {RUN_STATUS[item.status] ?? item.status}
          </button>
        })}
        {!jobs.data?.length && !jobs.isLoading && <p>暂无训练任务</p>}
      </aside>
      {run && (
        <section className="training-panel">
          <h2>{run.name}</h2>
          <p>{RUN_STATUS[run.status] ?? run.status} · {run.step} / {run.total_steps} {run.kind === 'samples' || run.kind === 'test' ? '张' : '步'}</p>
          <progress aria-label="训练进度" max={run.total_steps} value={Math.min(run.step, run.total_steps)} />
          {run.error && (isNotice(run.error) && run.kind === 'training'
            ? null : <p role="alert">{run.error}</p>)}
          {run.started_at && <p>开始于 {new Date(run.started_at).toLocaleString()}</p>}
          {children(run, jobs.data ?? [])}
        </section>
      )}
    </div>
  )
}
