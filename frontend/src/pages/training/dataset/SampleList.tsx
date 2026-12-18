import { ROOT, type Sample } from '../api'
import { formatSize, type ViewMode } from './format'

type Props = {
  datasetId: string
  samples: Sample[]
  view: ViewMode
  picked: ReadonlySet<string>
  focusedId: string
  onFocus: (sample: Sample) => void
  onToggle: (id: string) => void
  /** Pick every listed sample (true) or none of them (false). */
  onPickAll: (all: boolean) => void
}

function Caption({ sample }: { sample: Sample }) {
  if (sample.caption_error) return <span className="training-error" title={sample.caption_error}>反推失败</span>
  if (!sample.caption) return <span className="training-warn">无描述</span>
  return <span className="training-caption" title={sample.caption}>{sample.caption}</span>
}

/** The samples of a plain dataset: click anywhere on one to preview it, tick its box to pick it. */
export default function SampleList({ datasetId, samples, view, picked, focusedId, onFocus, onToggle, onPickAll }: Props) {
  const url = (sample: Sample) => `${ROOT}/datasets/${datasetId}/samples/${sample.id}`
  const all = samples.length > 0 && samples.every(sample => picked.has(sample.id))
  if (view === 'grid') {
    return (
      <div className="training-grid">
        {samples.map(sample => (
          <article key={sample.id} className="training-card" data-focused={sample.id === focusedId || undefined}
            data-picked={picked.has(sample.id) || undefined} onClick={() => onFocus(sample)}>
            <img loading="lazy" src={url(sample)} alt={sample.name} />
            <label onClick={e => e.stopPropagation()}>
              <input type="checkbox" checked={picked.has(sample.id)} onChange={() => onToggle(sample.id)} />
              <span>{sample.name}</span>
            </label>
            <small><Caption sample={sample} /></small>
          </article>
        ))}
      </div>
    )
  }
  return (
    <table className="training-table">
      <thead>
        <tr>
          <th scope="col"><input type="checkbox" aria-label="选择全部列出的素材" checked={all}
            disabled={!samples.length} onChange={() => onPickAll(!all)} /></th>
          <th scope="col">预览</th><th scope="col">素材名称</th><th scope="col">描述</th>
          <th scope="col">尺寸</th><th scope="col">大小</th>
        </tr>
      </thead>
      <tbody>
        {samples.map(sample => (
          <tr key={sample.id} data-focused={sample.id === focusedId || undefined} onClick={() => onFocus(sample)}>
            <td onClick={e => e.stopPropagation()}><input type="checkbox" aria-label={`选择 ${sample.name}`}
              checked={picked.has(sample.id)} onChange={() => onToggle(sample.id)} /></td>
            <td><img loading="lazy" src={url(sample)} alt={sample.name} /></td>
            <td>{sample.name}</td>
            <td><Caption sample={sample} /></td>
            <td>{sample.width} × {sample.height}</td>
            <td>{formatSize(sample.size)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
