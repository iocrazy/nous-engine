import { useState } from 'react'
import type { Dataset, DatasetMode } from '../api'
import { datasetSummary } from './format'

type Props = {
  datasets: Dataset[] | undefined
  datasetId: string
  /** A caption run is in flight: switching or creating would orphan it. */
  busy: boolean
  creating: boolean
  onSelect: (id: string) => void
  /** Resolves once created; the form closes only then. */
  onCreate: (name: string, mode: DatasetMode) => Promise<unknown>
}

/** The create form: name plus the two modes, each with one line on what it trains. */
export function CreateDatasetForm({ busy, creating, onCreate, onCancel }: {
  busy: boolean; creating: boolean; onCreate: Props['onCreate']; onCancel?: () => void
}) {
  const [name, setName] = useState('')
  const [mode, setMode] = useState<DatasetMode>('image')
  return (
    <form className="training-create" onSubmit={e => {
      e.preventDefault()
      onCreate(name.trim(), mode).then(() => { setName(''); onCancel?.() }, () => undefined)
    }}>
      <label>数据集名称<input value={name} maxLength={120} autoFocus placeholder="例如:角色 · 小狐狸"
        onChange={e => setName(e.target.value)} /></label>
      <div className="training-modes" role="radiogroup" aria-label="数据集模式">
        {([['image', '普通', '图片 + 描述,训练风格或角色'], ['edit', '编辑', '输入图 → 输出图,训练编辑指令']] as const)
          .map(([value, label, hint]) => (
            <label key={value} data-on={mode === value || undefined}>
              <input type="radio" name="dataset-mode" value={value} checked={mode === value}
                onChange={() => setMode(value)} />
              <strong>{label}</strong><small>{hint}</small>
            </label>
          ))}
      </div>
      <div className="training-toolbar">
        <button className="training-primary" disabled={!name.trim() || creating || busy}>创建</button>
        {onCancel && <button type="button" onClick={onCancel}>取消</button>}
      </div>
    </form>
  )
}

/** Left column of the dataset page: every dataset as a card, plus 「新建」. */
export default function DatasetCards({ datasets, datasetId, busy, creating, onSelect, onCreate }: Props) {
  const [open, setOpen] = useState(false)
  return (
    <section className="training-side-block" aria-label="数据集列表">
      <div className="training-side-title">
        <span>数据集</span>
        <button type="button" disabled={busy} onClick={() => setOpen(value => !value)}>{open ? '收起' : '+ 新建'}</button>
      </div>
      {open && <CreateDatasetForm busy={busy} creating={creating} onCreate={onCreate} onCancel={() => setOpen(false)} />}
      <div className="training-dataset-cards">
        {datasets?.map(item => (
          <button type="button" key={item.id} aria-pressed={item.id === datasetId} disabled={busy && item.id !== datasetId}
            title={busy && item.id !== datasetId ? 'AI 反推进行中,完成后再切换' : undefined}
            onClick={() => onSelect(item.id)}>
            <strong>{item.name}</strong>
            <small>{datasetSummary(item)}</small>
          </button>
        ))}
      </div>
    </section>
  )
}
