import { useState } from 'react'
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
  const [error, setError] = useState<Error | null>(null)

  return (
    <main className="training-studio console-page console-controls">
      <h1 className="console-title">训练工坊</h1>
      <nav className="training-tabs" aria-label="训练工坊导航">
        {TABS.map(item => <button type="button" key={item} aria-current={tab === item ? 'page' : undefined}
          onClick={() => { setStatus(''); setTab(item) }}>{item}</button>)}
      </nav>
      {error && <p role="alert" className="training-error">{error.message}</p>}
      {status && <p role="status" className="training-message">{status}</p>}

      {tab === '数据集' && (
        <DatasetTab datasetId={datasetId} setDatasetId={setDatasetId} picked={picked} setPicked={setPicked}
          setTab={setTab} setStatus={setStatus} onError={setError} />
      )}
      {tab === '模型与目录' && <ModelsTab onError={setError} />}
      {tab === '发起训练' && (
        <LaunchTab datasetId={datasetId} picked={picked} setTab={setTab} setJobId={setJobId} onError={setError} />
      )}
      {tab === '训练记录' && (
        <RunsTab jobId={jobId} setJobId={setJobId} setTab={setTab} setStatus={setStatus} onError={setError} />
      )}
      {tab === '效果预览' && (
        <PreviewTab jobId={jobId} setJobId={setJobId} setStatus={setStatus} onError={setError} />
      )}
    </main>
  )
}
