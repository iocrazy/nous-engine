import { ROOT, type Sample } from '../api'
import { captionState, formatSize, type ViewMode } from './format'

type Props = {
  datasetId: string
  samples: Sample[]
  view: ViewMode
  picked: ReadonlySet<string>
  focusedId: string
  onFocus: (sample: Sample) => void
  onToggle: (id: string) => void
}

export default function SampleList({ datasetId, samples, view, picked, focusedId, onFocus, onToggle }: Props) {
  const url = (sample: Sample) => `${ROOT}/datasets/${datasetId}/samples/${sample.id}`
  if (view === 'grid') {
    return (
      <div className="training-grid">
        {samples.map(sample => (
          <article key={sample.id} className="training-card" data-focused={sample.id === focusedId || undefined}>
            <button type="button" onClick={() => onFocus(sample)}>
              <img loading="lazy" src={url(sample)} alt={sample.name} />
            </button>
            <label><input type="checkbox" checked={picked.has(sample.id)} onChange={() => onToggle(sample.id)} />
              {sample.name}</label>
            <small title={sample.caption_error ?? undefined}>{captionState(sample)}</small>
          </article>
        ))}
      </div>
    )
  }
  return (
    <table className="training-table">
      <thead>
        <tr><th>选择</th><th>缩略图</th><th>显示名</th><th>描述</th><th>大小</th><th>尺寸</th></tr>
      </thead>
      <tbody>
        {samples.map(sample => (
          <tr key={sample.id} data-focused={sample.id === focusedId || undefined}>
            <td><input type="checkbox" aria-label={`选择 ${sample.name}`} checked={picked.has(sample.id)}
              onChange={() => onToggle(sample.id)} /></td>
            <td><button type="button" onClick={() => onFocus(sample)}>
              <img loading="lazy" src={url(sample)} alt={sample.name} /></button></td>
            <td>{sample.name}</td>
            <td title={sample.caption_error ?? undefined}>{captionState(sample)}</td>
            <td>{formatSize(sample.size)}</td>
            <td>{sample.width} × {sample.height}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
