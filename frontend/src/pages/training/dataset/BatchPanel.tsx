import { useState } from 'react'
import type { Sample } from '../api'
import CaptionEditTab from './CaptionEditTab'
import CaptionRunTab from './CaptionRunTab'
import DedupeTab from './DedupeTab'
import OrganizeTab from './OrganizeTab'
import RegroupTab from './RegroupTab'
import ReorderTab from './ReorderTab'
import RenameTab from './RenameTab'
import type { BatchContext } from './batchContext'

const PANELS = ['重命名', '整理', 'AI 反推', '描述', '重排', '去重'] as const
const EDIT_PANELS = ['整理', 'AI 反推', '描述', '去重', '改组'] as const
type Panel = typeof PANELS[number] | typeof EDIT_PANELS[number]

export const EDIT_INSTRUCTION = '对比输入图和输出图,用一句编辑指令描述从输入到输出的变化。'

/** Edit datasets: captions act on the picked groups' outputs, 改组 on the samples clicked in the grid. */
export type EditBatch = {
  outputs: Sample[]
  /** Hint when `outputs` is empty. */
  needOutputs: string
  pickedSamples: Sample[]
  clearPickedSamples: () => void
}

type Props = { ctx: BatchContext; captionModel: string | null; onCaptionBusy: (busy: boolean) => void; edit?: EditBatch }

/**
 * Batch tools over the picked samples (plain) or groups (`edit`). All stay mounted so a running caption job
 * survives sub-tab switches; edit datasets hide 重命名 / 重排 and add 改组.
 */
export default function BatchPanel({ ctx, captionModel, onCaptionBusy, edit }: Props) {
  const panels: readonly Panel[] = edit ? EDIT_PANELS : PANELS
  const [panel, setPanel] = useState<Panel>(panels[0])
  const show = (name: Panel) => ({ hidden: panel !== name })
  const captionCtx = edit ? { ...ctx, targets: edit.outputs, needPick: edit.needOutputs } : ctx
  return (
    <section className="training-panel" aria-label="批量操作">
      <div className="training-segment" role="group" aria-label="批量操作类型">
        {panels.map(name => (
          <button type="button" key={name} aria-pressed={panel === name} onClick={() => setPanel(name)}>{name}</button>
        ))}
      </div>
      {!edit && <div {...show('重命名')}><RenameTab ctx={ctx} /></div>}
      <div {...show('整理')}><OrganizeTab ctx={ctx} move={!edit} /></div>
      <div {...show('AI 反推')}>
        <CaptionRunTab ctx={captionCtx} model={captionModel} onBusy={onCaptionBusy}
          defaultInstruction={edit ? EDIT_INSTRUCTION : undefined} listFailures={Boolean(edit)} />
      </div>
      <div {...show('描述')}><CaptionEditTab ctx={captionCtx} /></div>
      {!edit && <div {...show('重排')}><ReorderTab ctx={ctx} /></div>}
      <div {...show('去重')}><DedupeTab ctx={{ ...ctx, active: ctx.active && panel === '去重' }} edit={Boolean(edit)} /></div>
      {edit && (
        <div {...show('改组')}>
          <RegroupTab ctx={ctx} samples={edit.pickedSamples} onDone={edit.clearPickedSamples} />
        </div>
      )}
    </section>
  )
}
