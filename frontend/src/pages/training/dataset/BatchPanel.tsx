import { useState } from 'react'
import CaptionEditTab from './CaptionEditTab'
import CaptionRunTab from './CaptionRunTab'
import DedupeTab from './DedupeTab'
import OrganizeTab from './OrganizeTab'
import ReorderTab from './ReorderTab'
import RenameTab from './RenameTab'
import type { BatchContext } from './batchContext'

const PANELS = ['重命名', '整理', 'AI 反推', '描述', '重排', '去重'] as const
type Panel = typeof PANELS[number]

type Props = { ctx: BatchContext; captionModel: string | null; onCaptionBusy: (busy: boolean) => void }

/** Six batch tools over the picked samples. All stay mounted so a running caption job survives sub-tab switches. */
export default function BatchPanel({ ctx, captionModel, onCaptionBusy }: Props) {
  const [panel, setPanel] = useState<Panel>('重命名')
  const show = (name: Panel) => ({ hidden: panel !== name })
  return (
    <section className="training-panel" aria-label="批量操作">
      <div className="training-segment" role="group" aria-label="批量操作类型">
        {PANELS.map(name => (
          <button type="button" key={name} aria-pressed={panel === name} onClick={() => setPanel(name)}>{name}</button>
        ))}
      </div>
      <div {...show('重命名')}><RenameTab ctx={ctx} /></div>
      <div {...show('整理')}><OrganizeTab ctx={ctx} /></div>
      <div {...show('AI 反推')}><CaptionRunTab ctx={ctx} model={captionModel} onBusy={onCaptionBusy} /></div>
      <div {...show('描述')}><CaptionEditTab ctx={ctx} /></div>
      <div {...show('重排')}><ReorderTab ctx={ctx} /></div>
      <div {...show('去重')}><DedupeTab ctx={{ ...ctx, active: ctx.active && panel === '去重' }} /></div>
    </section>
  )
}
