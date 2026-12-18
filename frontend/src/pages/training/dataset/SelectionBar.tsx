import { useState } from 'react'
import { invertSelection, selectInterval } from './selection'

type Props = {
  /** Ids of the currently visible (filtered + sorted) samples, in display order. */
  visibleIds: string[]
  /** The shell's picked ids (may include ids outside the visible set). */
  picked: string[]
  /** Number of picked samples that still exist in the dataset. */
  pickedCount: number
  /** Replace the picked set among the visible ids; picked ids that are not visible stay untouched. */
  onReplaceVisible: (ids: string[]) => void
  onClear: () => void
  /** Unit after the picked count, e.g. 「组」. */
  unit?: string
}

export default function SelectionBar({ visibleIds, picked, pickedCount, onReplaceVisible, onClear, unit = '' }: Props) {
  const [start, setStart] = useState(1)
  const [step, setStep] = useState(2)
  return (
    <div className="training-toolbar training-selection" role="group" aria-label="选择工具">
      <button disabled={!visibleIds.length} onClick={() => onReplaceVisible(visibleIds)}>全选</button>
      <button disabled={!visibleIds.length} onClick={() => onReplaceVisible(invertSelection(visibleIds, picked))}>反选</button>
      <button disabled={!picked.length} onClick={onClear}>清空</button>
      <label>起始<input type="number" min={1} value={start} onChange={e => setStart(Number(e.target.value))} /></label>
      <label>间隔<input type="number" min={1} value={step} onChange={e => setStep(Number(e.target.value))} /></label>
      <button disabled={!visibleIds.length} onClick={() => onReplaceVisible(selectInterval(visibleIds, start, step))}>按间隔选择</button>
      <span role="status">已选 {pickedCount}{unit && ` ${unit}`}</span>
    </div>
  )
}
