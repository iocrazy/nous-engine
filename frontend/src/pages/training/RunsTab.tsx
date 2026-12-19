import { useEffect, useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import HardwarePanel from './HardwarePanel'
import JobShell from './JobShell'
import LossChart from './LossChart'
import RunConfig from './RunConfig'
import SamplesGrid, { LiveSamplesGrid } from './SamplesGrid'
import { ACTIVE, RETRYABLE, request, type Run, type RunDetail, type Tab } from './api'
import { duration, runPace } from './pace'
import { isNotice, type SamplePair } from './samples'

const CANCEL_LABEL: Record<Run['kind'], string> = { samples: '取消样图', test: '取消测试', preview: '取消训练', training: '取消训练' }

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
    <div className="training-runs">
      <JobShell active={active} viewing={viewing} jobId={jobId} setJobId={setJobId} setStatus={setStatus} onError={onError} onSelect={onPick}
        error={manageRun.error} showMode initialFilter="training"
        empty={<div className="training-empty">
          <strong>还没有训练任务</strong>
          <span>在「数据集」里选好素材,到「发起训练」开始第一次训练。</span>
          <button type="button" className="training-primary" onClick={() => setTab('发起训练')}>去发起训练</button>
        </div>}
        actions={run => <>
          {ACTIVE.includes(run.status) && <button disabled={manageRun.isPending || run.status === 'cancelling'}
            onClick={() => manageRun.mutate('cancel')}>{CANCEL_LABEL[run.kind]}</button>}
          {RETRYABLE.includes(run.status) && <button disabled={manageRun.isPending}
            onClick={() => manageRun.mutate('retry')}>{run.kind === 'test' ? '重新测试' : '使用原快照重试'}</button>}
          {run.kind === 'test'
            ? <button disabled={run.status !== 'completed'} onClick={() => setTab('效果预览')}>查看对比</button>
            : <button className="training-primary" disabled={!run.artifacts.length && run.kind !== 'preview'}
              onClick={() => setTab('效果预览')}>{run.kind === 'training' ? '去对比 checkpoint →' : '查看产物'}</button>}
        </>}>
        {(run, runs) => {
          // The detail stops polling once completed; the polled list still catches a samples run (or notice)
          // the detail missed.
          const listed = runs.find(item => item.id === run.id)
          const samplesRun = run.samples_run ?? listed?.samples_run ?? null
          const notice = [run.error, listed?.error ?? null].find(isNotice) ?? null
          const training = run.kind === 'training'
          return <>
            {training && <RunOverview run={run} active={active} />}
            {training && notice && <p role="status" className="training-notice">{notice}</p>}
            {training && (
              <section className="training-launch-card" aria-label="Loss">
                <div className="training-card-title"><strong>Loss</strong>
                  <small className="training-hint">最近 {run.loss.length} 个记录点</small></div>
                {run.loss.length > 0 ? <LossChart run={run} viewing={viewing} />
                  : <p className="training-empty training-empty-small">训练开始记录 loss 后会在这里画出曲线</p>}
              </section>
            )}
            {(samplesRun || (training && run.live_samples)) && (
              <section className="training-launch-card" aria-label="样图">
                <div className="training-card-title"><strong>样图</strong>
                  <small className="training-hint">点 LoRA 的格子与同一提示词的底模图对比</small></div>
                {samplesRun && <SamplesGrid key={samplesRun} samplesRun={samplesRun} viewing={viewing} onOpen={onOpenSample} />}
                {training && run.live_samples && <LiveSamplesGrid key={run.id} run={run} live={run.live_samples}
                  onOpen={onOpenSample} />}
              </section>
            )}
            <section className="training-launch-card" aria-label="备注与参数">
              <div className="training-card-title"><strong>备注与参数</strong></div>
              <RunConfig key={run.id} run={run} viewing={viewing} />
            </section>
            <details className="training-launch-card training-log" open={run.status === 'failed' || undefined}>
              <summary>训练日志</summary>
              <pre aria-label="训练日志">{run.log || '暂无日志'}</pre>
            </details>
          </>
        }}
      </JobShell>
    </div>
  )
}

/** 运行概览: steps, latest loss, speed, time left and the training card's live readout. */
function RunOverview({ run, active }: { run: RunDetail; active: boolean }) {
  const running = ACTIVE.includes(run.status)
  const now = useNow(running)
  const pace = runPace(run, now)
  const last = run.loss.at(-1)?.loss
  return (
    <section className="training-launch-card training-overview" aria-label="运行概览">
      <div className="training-metrics">
        <div><small>步数</small><strong>{run.step} / {run.total_steps}</strong></div>
        <div><small>最新 Loss</small><strong>{last === undefined ? '—' : Number(last.toPrecision(4))}</strong></div>
        <div><small>步速</small><strong>{pace.perMinute === null ? '—' : `${pace.perMinute.toFixed(1)} 步/分`}</strong></div>
        <div><small>{running ? '预计剩余' : '用时'}</small>
          <strong>{duration(running ? pace.remainingMs : pace.elapsedMs)}</strong></div>
      </div>
      <progress aria-label="训练进度" max={run.total_steps} value={Math.min(run.step, run.total_steps)} />
      {running && <small className="training-hint">步速按开始时间估算,含加载模型的时间,刚开始时偏慢</small>}
      <HardwarePanel active={active} />
    </section>
  )
}

/** The current time, ticking every second while `ticking`. */
function useNow(ticking: boolean) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!ticking) return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [ticking])
  return now
}
