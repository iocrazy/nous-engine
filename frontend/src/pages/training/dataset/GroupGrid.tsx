import type { ReactNode } from 'react'
import { ROOT } from '../api'
import type { GroupRow } from './groups'

type Props = {
  datasetId: string
  rows: GroupRow[]
  /** Column heads, output first. */
  heads: ReactNode
  pickedKeys: ReadonlySet<string>
  pickedSamples: ReadonlySet<string>
  focusedKey: string
  onToggleGroup: (key: string) => void
  onToggleSample: (id: string) => void
  onFocus: (key: string) => void
}

/**
 * One row per group, one column per slot (output first). Clicking a row opens the group on the right; its checkbox
 * picks it for training and the batch tools. ⌘/Ctrl- or Shift-clicking a thumbnail picks that single sample (改组).
 */
export default function GroupGrid({
  datasetId, rows, heads, pickedKeys, pickedSamples, focusedKey, onToggleGroup, onToggleSample, onFocus,
}: Props) {
  const all = rows.length > 0 && rows.every(row => pickedKeys.has(row.key))
  return (
    <table className="training-groups">
      <thead>
        <tr>
          <th scope="col">
            <label className="training-check" onClick={e => e.stopPropagation()}>
              <input type="checkbox" aria-label="选择全部组" checked={all} disabled={!rows.length}
                onChange={() => rows.forEach(row => { if (pickedKeys.has(row.key) === all) onToggleGroup(row.key) })} />组
            </label>
          </th>
          {heads}
        </tr>
      </thead>
      <tbody>
        {rows.map(row => (
          <tr key={row.key} data-picked={pickedKeys.has(row.key) || undefined} data-problem={row.problems.length > 0 || undefined}
            data-focused={row.key === focusedKey || undefined} onClick={() => onFocus(row.key)}>
            <th scope="row">
              <label className="training-check" onClick={e => e.stopPropagation()}>
                <input type="checkbox" aria-label={`选择组 ${row.key}`} checked={pickedKeys.has(row.key)}
                  onChange={() => onToggleGroup(row.key)} />{row.key}
              </label>
              {row.problems.length > 0 && <small className="training-error">{row.problems.join('、')}</small>}
              {row.cells[0][0]?.caption && <small className="training-caption" title={row.cells[0][0].caption}>
                {row.cells[0][0].caption}</small>}
            </th>
            {row.cells.map((cell, slot) => cell.length === 0 ? (
              <td key={slot}><div className="training-missing-tile">缺少</div></td>
            ) : (
              <td key={slot}>
                <div className="training-cells">
                  {cell.map(sample => (
                    <button type="button" key={sample.id} className="training-cell"
                      aria-pressed={pickedSamples.has(sample.id)} title={`${sample.name}\n按住 ⌘/Ctrl 或 Shift 点击:选中素材用于改组`}
                      onClick={event => {
                        if (event.metaKey || event.ctrlKey || event.shiftKey) {
                          event.stopPropagation()
                          onToggleSample(sample.id)
                        }
                      }}>
                      <img loading="lazy" src={`${ROOT}/datasets/${datasetId}/samples/${sample.id}`} alt={sample.name} />
                      <span>{sample.name}</span>
                    </button>
                  ))}
                </div>
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}
