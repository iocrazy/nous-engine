import { useEffect, useState, type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import { ACTIVE, ROOT, RUN_STATUS, useReportError, type Run, type RunDetail } from './api'
import { defaultJob, runModeBadge } from './runMode'
import { isNotice } from './samples'
import QueuePanel from './QueuePanel'

type Filter = 'training' | 'other' | 'all'
const FILTERS: [Filter, string][] = [['training', '训练'], ['other', '对比与测试'], ['all', '全部']]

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
  /** The list filter to start with; the selected job is always listed. */
  initialFilter?: Filter
  /** Shown instead of the detail when there is no job at all. */
  empty?: ReactNode
  /** Buttons for the detail header (cancel, retry…). */
  actions?: (run: RunDetail, runs: Run[]) => ReactNode
  /** `runs` is the loaded job list, e.g. to find a preview's source training run. */
  children: (run: RunDetail, runs: Run[]) => ReactNode
}

const time = (value: string | null) => value ? new Date(value).toLocaleString(undefined, {
  month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit',
}) : ''

/** The job list and run header shared by the 训练记录 and 效果预览 tabs. */
export default function JobShell({
  active, viewing, jobId, setJobId, setStatus, onError, error, onSelect, showMode = false, initialFilter = 'all', empty,
  actions, children,
}: Props) {
  const [filter, setFilter] = useState<Filter>(initialFilter)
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
  // Open on the newest training run instead of an empty page.
  const first = defaultJob(jobs.data ?? [])
  useEffect(() => { if (active && !jobId && first) setJobId(first) }, [active, jobId, first, setJobId])
  const run = job.data
  if (!active) return null
  const all = jobs.data ?? []
  const listed = all.filter(item => item.id === jobId || filter === 'all'
    || (filter === 'training') === (item.kind === 'training'))

  return (
    <div className="training-jobs">
      <aside className="training-job-list" aria-label="训练任务">
        <QueuePanel viewing={viewing} runs={all} jobId={jobId}
          onSelect={id => { setJobId(id); onSelect?.(); setStatus('') }} />
        <div className="training-chips" role="group" aria-label="任务筛选">
          {FILTERS.map(([key, label]) => <button type="button" key={key} aria-pressed={filter === key}
            onClick={() => setFilter(key)}>{label}</button>)}
        </div>
        {listed.map(item => {
          // A test run is never a training: label it even where modes are not shown.
          const badge = showMode || item.kind === 'test' ? runModeBadge(item, all) : null
          return (
            <button type="button" key={item.id} aria-pressed={jobId === item.id} data-status={item.status}
              onClick={() => { setJobId(item.id); onSelect?.(); setStatus('') }}>
              <span className="training-job-name"><i aria-hidden />{item.name}</span>
              <small>{badge && <span className="training-badge">{badge}</span>}
                {RUN_STATUS[item.status] ?? item.status} · {time(item.started_at)}</small>
            </button>
          )
        })}
        {!all.length && !jobs.isLoading && <p className="training-hint">暂无训练任务</p>}
        {all.length > 0 && !listed.length && <p className="training-hint">这一类还没有任务</p>}
      </aside>
      {run ? (
        <section className="training-job-detail">
          <div className="training-job-head">
            <div className="training-page-head">
              <h2>{run.name}</h2>
              <small>
                <span className="training-status" data-status={run.status}>{RUN_STATUS[run.status] ?? run.status}</span>
                {run.started_at && <> · 开始于 {new Date(run.started_at).toLocaleString()}</>}
                {run.finished_at && <> · 结束于 {new Date(run.finished_at).toLocaleString()}</>}
              </small>
            </div>
            <div className="training-toolbar">{actions?.(run, all)}</div>
          </div>
          {run.error && (isNotice(run.error) && run.kind === 'training'
            ? null : <p role="alert" className="training-error">{run.error}</p>)}
          {run.kind !== 'training' && (
            <div className="training-inspector-row">
              <progress aria-label="任务进度" max={run.total_steps} value={Math.min(run.step, run.total_steps)} />
              <small>{run.step} / {run.total_steps} 张</small>
            </div>
          )}
          {children(run, all)}
        </section>
      ) : !all.length && !jobs.isLoading ? (
        <section className="training-job-detail">{empty}</section>
      ) : <section className="training-job-detail"><p className="training-empty">正在加载…</p></section>}
    </div>
  )
}
