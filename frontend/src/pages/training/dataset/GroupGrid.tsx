import type { ReactNode } from 'react'
import { ROOT, type Sample } from '../api'
import type { GroupRow } from './groups'

type Props = {
  datasetId: string
  rows: GroupRow[]
  /** Column heads, output first. */
  heads: ReactNode
  pickedKeys: ReadonlySet<string>
  pickedSamples: ReadonlySet<string>
  focusedId: string
  onToggleGroup: (key: string) => void
  onToggleSample: (id: string) => void
  onFocus: (sample: Sample) => void
}

/**
 * One row per group, one column per slot. The row checkbox picks the group (training and batch tools);
 * clicking a thumbnail picks that single sample (for 改组). Missing cells and unusable rows are marked.
 */
export default function GroupGrid({
  datasetId, rows, heads, pickedKeys, pickedSamples, focusedId, onToggleGroup, onToggleSample, onFocus,
}: Props) {
  return (
    <table className="training-table training-groups">
      <thead><tr><th scope="col">组</th>{heads}</tr></thead>
      <tbody>
        {rows.map(row => (
          <tr key={row.key} data-picked={pickedKeys.has(row.key) || undefined} data-problem={row.problems.length > 0 || undefined}>
            <th scope="row">
              <label className="training-check">
                <input type="checkbox" aria-label={`选择组 ${row.key}`} checked={pickedKeys.has(row.key)}
                  onChange={() => onToggleGroup(row.key)} />{row.key}
              </label>
              {row.problems.length > 0 && <small className="training-error">{row.problems.join('、')}</small>}
            </th>
            {row.cells.map((cell, slot) => cell.length === 0 ? (
              <td key={slot} className="training-missing">缺少</td>
            ) : (
              <td key={slot}>
                {cell.map(sample => (
                  <div key={sample.id} className="training-cell" data-picked={pickedSamples.has(sample.id) || undefined}
                    data-focused={sample.id === focusedId || undefined}>
                    <button type="button" aria-pressed={pickedSamples.has(sample.id)} title="点选素材（用于改组）"
                      onClick={() => onToggleSample(sample.id)}>
                      <img loading="lazy" src={`${ROOT}/datasets/${datasetId}/samples/${sample.id}`} alt={sample.name} />
                    </button>
                    <span>{sample.name}</span>
                    {slot === 0 && (
                      <span className="training-segment">
                        {sample.caption && <small className="training-badge" title={sample.caption}>TXT</small>}
                        {sample.caption_error && <small className="training-error" title={sample.caption_error}>反推失败</small>}
                        <button type="button" onClick={() => onFocus(sample)}>编辑描述</button>
                      </span>
                    )}
                  </div>
                ))}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}
