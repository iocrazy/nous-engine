import { useMemo, useState } from 'react'
import DatasetTab from './training/DatasetTab'
import LaunchTab from './training/LaunchTab'
import ModelsTab from './training/ModelsTab'
import PreviewTab from './training/PreviewTab'
import RunsTab from './training/RunsTab'
import TesterTab from './training/TesterTab'
import { ACTIVE, TABS, useRuns, type Tab } from './training/api'
import type { SamplePair } from './training/samples'
import { orderPickedForLaunch } from './training/dataset/selection'
import './TrainingStudio.css'

export default function TrainingStudio() {
  const [tab, setTab] = useState<Tab>('数据集')
  const [datasetId, setDatasetId] = useState('')
  const [picked, setPicked] = useState<string[]>([])
  // The dataset tab's display order; launch gets the picked ids in that order, minus deleted ones.
  const [displayIds, setDisplayIds] = useState<string[]>([])
  const launchIds = useMemo(() => orderPickedForLaunch(displayIds, picked), [displayIds, picked])
  const [jobId, setJobId] = useState('')
  const [status, setStatus] = useState('')
  const [divider, setDivider] = useState(50)
  // A sample-grid cell opened for comparison; any other job pick drops it.
  const [pair, setPair] = useState<SamplePair | null>(null)
  const pickJob = () => { setDivider(50); setPair(null) }
  const openSample = (next: SamplePair) => {
    setDivider(50)
    setPair(next)
    setJobId(next.source)
    setStatus('')
    setTab('效果预览')
  }
  const [errors, setErrors] = useState<Partial<Record<Tab, Error | null>>>({})
  // One stable reporter per tab so every tab can stay mounted and its error survives tab switches.
  const report = useMemo(() => Object.fromEntries(TABS.map(name => [
    name, (error: Error | null) => setErrors(current => current[name] === error ? current : { ...current, [name]: error }),
  ])) as Record<Tab, (error: Error | null) => void>, [])
  const error = TABS.map(name => errors[name]).find(Boolean)
  const env = tab === '模型与环境' || tab === '发起训练'
  const viewing = tab === '训练记录' || tab === '效果预览'
  const hide = (name: Tab) => tab !== name
  // The header's queue pill: training runs and every other job (previews, samples, tests) waiting or running.
  const runs = useRuns(true, 5000)
  const training = runs.data?.filter(run => run.kind === 'training' && ['preparing', 'running'].includes(run.status)).length ?? 0
  const waiting = runs.data?.filter(run => ACTIVE.includes(run.status)).length ?? 0

  return (
    <main className="training-studio console-page console-controls">
      <header className="training-head">
        <div>
          <h1 className="console-title">训练工坊</h1>
          <small>数据集 → 训练 → 对比 → 发布</small>
        </div>
        <nav className="training-tabs" aria-label="训练工坊导航">
          {TABS.map(item => <button type="button" key={item} aria-current={tab === item ? 'page' : undefined}
            onClick={() => { setStatus(''); setTab(item) }}>{item}</button>)}
        </nav>
        <button type="button" className="training-queue" onClick={() => { setStatus(''); setTab('训练记录') }}
          title="打开训练记录">
          <span data-busy={waiting > 0 || undefined} aria-hidden />
          {training ? `${training} 个训练中` : '没有训练'}
          <small>{waiting - training > 0 ? `另有 ${waiting - training} 个任务` : '队列空闲'}</small>
        </button>
      </header>
      {error && <p role="alert" className="training-error">{error.message}</p>}
      {status && <p role="status" className="training-message">{status}</p>}

      <div hidden={hide('数据集')}>
        <DatasetTab active={tab === '数据集'} datasetId={datasetId} setDatasetId={setDatasetId} picked={picked}
          setPicked={setPicked} onDisplayIds={setDisplayIds} setTab={setTab} setStatus={setStatus}
          onError={report['数据集']} />
      </div>
      <div hidden={hide('模型与环境')}><ModelsTab active={tab === '模型与环境'} envActive={env} onError={report['模型与环境']} /></div>
      <div hidden={hide('发起训练')}>
        <LaunchTab active={tab === '发起训练'} envActive={env} datasetId={datasetId} picked={launchIds} setTab={setTab}
          setJobId={setJobId} onError={report['发起训练']} />
      </div>
      <div hidden={hide('训练记录')}>
        <RunsTab active={tab === '训练记录'} viewing={viewing} jobId={jobId} setJobId={setJobId} setTab={setTab}
          setStatus={setStatus} onPick={pickJob} onOpenSample={openSample} onError={report['训练记录']} />
      </div>
      <div hidden={hide('效果预览')}>
        <PreviewTab active={tab === '效果预览'} viewing={viewing} jobId={jobId} setJobId={setJobId}
          setStatus={setStatus} divider={divider} setDivider={setDivider}
          pair={pair} onPick={pickJob} onError={report['效果预览']} />
      </div>
      <div hidden={hide('LoRA 测试')}>
        <TesterTab active={tab === 'LoRA 测试'} onError={report['LoRA 测试']} />
      </div>
    </main>
  )
}
