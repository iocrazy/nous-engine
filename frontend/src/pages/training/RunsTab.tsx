import { useMutation, useQueryClient } from '@tanstack/react-query'
import JobShell from './JobShell'
import SamplesGrid from './SamplesGrid'
import { ACTIVE, RETRYABLE, request, type Run, type Tab } from './api'
import { isNotice, type SamplePair } from './samples'

type Props = {
  active: boolean
  viewing: boolean
  jobId: string
  setJobId: (id: string) => void
  setTab: (tab: Tab) => void
  setStatus: (status: string) => void
  onPick: () => void
  onOpenSample: (pair: SamplePair) => void
  onError: (error: Error | null) => void
}

export default function RunsTab({ active, viewing, jobId, setJobId, setTab, setStatus, onPick, onOpenSample, onError }: Props) {
  const client = useQueryClient()
  const manageRun = useMutation({
    mutationFn: (action: 'cancel' | 'retry') => request<Run>(`/runs/${jobId}/${action}`, 'POST'),
    onSuccess: async (result) => {
      setJobId(result.id)
      await Promise.all([
        client.invalidateQueries({ queryKey: ['training', 'runs'] }),
        client.invalidateQueries({ queryKey: ['training', 'run', result.id] }),
      ])
    },
  })

  return (
    <JobShell active={active} viewing={viewing} jobId={jobId} setJobId={setJobId} setStatus={setStatus} onError={onError} onSelect={onPick}
      error={manageRun.error} showMode>
      {(run, runs) => {
        // The detail stops polling once completed; the polled list still catches a samples run (or notice)
        // the detail missed.
        const listed = runs.find(item => item.id === run.id)
        const samplesRun = run.samples_run ?? listed?.samples_run ?? null
        const notice = [run.error, listed?.error ?? null].find(isNotice) ?? null
        return <>
          {ACTIVE.includes(run.status) && <button disabled={manageRun.isPending || run.status === 'cancelling'}
            onClick={() => manageRun.mutate('cancel')}>{run.kind === 'samples' ? '取消样图' : '取消训练'}</button>}
          {RETRYABLE.includes(run.status) && <button disabled={manageRun.isPending}
            onClick={() => manageRun.mutate('retry')}>使用原快照重试</button>}
          {run.kind === 'training' && notice && <p role="status" className="training-notice">{notice}</p>}
          {samplesRun && <SamplesGrid key={samplesRun} samplesRun={samplesRun} viewing={viewing} onOpen={onOpenSample} />}
          <button disabled={!run.artifacts.length && run.kind !== 'preview'} onClick={() => setTab('效果预览')}>查看产物</button>
          <pre aria-label="训练日志">{run.log || '暂无日志'}</pre>
        </>
      }}
    </JobShell>
  )
}
