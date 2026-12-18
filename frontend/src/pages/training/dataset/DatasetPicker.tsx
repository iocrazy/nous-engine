import { useState } from 'react'
import type { Dataset, DatasetMode } from '../api'

type Props = {
  datasets: Dataset[] | undefined
  datasetId: string
  /** A caption run is in flight: switching or creating would orphan it. */
  busy: boolean
  creating: boolean
  onSelect: (id: string) => void
  /** Resolves once created; the name field is cleared only then. */
  onCreate: (name: string, mode: DatasetMode) => Promise<unknown>
}

/** Dataset select + create row, shared by the plain and the edit dataset page. */
export default function DatasetPicker({ datasets, datasetId, busy, creating, onSelect, onCreate }: Props) {
  const [name, setName] = useState('')
  const [mode, setMode] = useState<DatasetMode>('image')
  return (
    <div className="training-toolbar">
      <label>数据集
        <select value={datasetId} disabled={busy} onChange={e => onSelect(e.target.value)}>
          <option value="">选择数据集</option>
          {datasets?.map(item => (
            <option key={item.id} value={item.id}>{item.name} · {item.count} 张{item.mode === 'edit' ? ' · 编辑' : ''}</option>
          ))}
        </select>
      </label>
      <form onSubmit={e => {
        e.preventDefault()
        onCreate(name, mode).then(() => setName(''), () => undefined)
      }}>
        <label>新建数据集<input value={name} maxLength={120} onChange={e => setName(e.target.value)} /></label>
        <div className="training-segment" role="radiogroup" aria-label="数据集模式">
          {([['image', '普通'], ['edit', '编辑']] as const).map(([value, label]) => (
            <label key={value} className="training-check">
              <input type="radio" name="dataset-mode" value={value} checked={mode === value}
                onChange={() => setMode(value)} />{label}
            </label>
          ))}
        </div>
        <button disabled={!name.trim() || creating || busy}>创建</button>
      </form>
    </div>
  )
}
