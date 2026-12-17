import { useMemo, useState } from 'react'
import DatasetTab from './training/DatasetTab'
import LaunchTab from './training/LaunchTab'
import ModelsTab from './training/ModelsTab'
import PreviewTab from './training/PreviewTab'
import RunsTab from './training/RunsTab'
import { TABS, type Tab } from './training/api'
import './TrainingStudio.css'

export default function TrainingStudio() {
  const [tab, setTab] = useState<Tab>('数据集')
  const [datasetId, setDatasetId] = useState('')
  const [picked, setPicked] = useState<string[]>([])
  const [jobId, setJobId] = useState('')
  const [status, setStatus] = useState('')
  const [errors, setErrors] = useState<Partial<Record<Tab, Error | null>>>({})
  // One stable reporter per tab so every tab can stay mounted and its error survives tab switches.
  const report = useMemo(() => Object.fromEntries(TABS.map(name => [
    name, (error: Error | null) => setErrors(current => current[name] === error ? current : { ...current, [name]: error }),
  ])) as Record<Tab, (error: Error | null) => void>, [])
  const error = TABS.map(name => errors[name]).find(Boolean)
  const hide = (name: Tab) => tab !== name

  return (
    <main className="training-studio console-page console-controls">
      <h1 className="console-title">训练工坊</h1>
      <nav className="training-tabs" aria-label="训练工坊导航">
        {TABS.map(item => <button type="button" key={item} aria-current={tab === item ? 'page' : undefined}
          onClick={() => { setStatus(''); setTab(item) }}>{item}</button>)}
      </nav>
      {error && <p role="alert" className="training-error">{error.message}</p>}
      {status && <p role="status" className="training-message">{status}</p>}

      <div hidden={hide('数据集')}>
        <DatasetTab active={tab === '数据集'} datasetId={datasetId} setDatasetId={setDatasetId} picked={picked}
          setPicked={setPicked} setTab={setTab} setStatus={setStatus} onError={report['数据集']} />
      </div>
      <div hidden={hide('模型与目录')}><ModelsTab active={tab === '模型与目录'} onError={report['模型与目录']} /></div>
      <div hidden={hide('发起训练')}>
        <LaunchTab active={tab === '发起训练'} datasetId={datasetId} picked={picked} setTab={setTab}
          setJobId={setJobId} onError={report['发起训练']} />
      </div>
      <div hidden={hide('训练记录')}>
        <RunsTab active={tab === '训练记录'} jobId={jobId} setJobId={setJobId} setTab={setTab}
          setStatus={setStatus} onError={report['训练记录']} />
      </div>
      <div hidden={hide('效果预览')}>
        <PreviewTab active={tab === '效果预览'} jobId={jobId} setJobId={setJobId}
          setStatus={setStatus} onError={report['效果预览']} />
      </div>
    </main>
  )
}
