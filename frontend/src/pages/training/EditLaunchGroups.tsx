import { ROOT } from './api'
import type { GroupRow } from './dataset/groups'
import type { GroupIssue } from './launch'

type Props = {
  datasetId: string
  slots: string[]
  /** Picked groups in launch order. */
  rows: GroupRow[]
  /** Groups that keep 开始训练 disabled, with the reasons that apply now. */
  blocked: GroupIssue[]
}

/** Launch preview of an edit dataset: one line per picked group,「输入 1 … 输入 n → 目标」. */
export default function EditLaunchGroups({ datasetId, slots, rows, blocked }: Props) {
  const reasons = new Map(blocked.map(item => [item.key, item.problems]))
  const thumb = (row: GroupRow, slot: number, label: string) => {
    const sample = row.cells[slot]?.[0]
    return sample
      ? <img key={slot} loading="lazy" src={`${ROOT}/datasets/${datasetId}/samples/${sample.id}`}
        alt={`${label} · ${sample.name}`} title={`${label} · ${sample.name}`} />
      : <span key={slot} className="training-missing" title={`${label}缺少`}>缺少</span>
  }
  return (
    <ul className="training-launch-groups" aria-label="已选样本组">
      {rows.map(row => {
        const problems = reasons.get(row.key)
        return (
          <li key={row.key} data-problem={problems ? true : undefined}>
            <strong>组 {row.key}</strong>
            {slots.map((name, index) => thumb(row, index + 1, `输入 ${index + 1}${name ? `（${name}）` : ''}`))}
            <span aria-hidden>→</span>
            {thumb(row, 0, '目标')}
            {problems && <small className="training-error">{problems.join('、')}</small>}
          </li>
        )
      })}
    </ul>
  )
}
