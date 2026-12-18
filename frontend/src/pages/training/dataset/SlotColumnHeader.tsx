import { useState } from 'react'
import DropZone from './DropZone'
import type { SlotOp } from './groups'

const IMAGE = /\.(jpe?g|png|webp)$/i
const IMAGE_OR_TXT = /\.(jpe?g|png|webp|txt)$/i

type Props = {
  /** 0 = output column, n = input slot n. */
  slot: number
  slots: string[]
  /** A slot change is in flight. */
  busy: boolean
  uploading: boolean
  onSlotOp: (op: SlotOp) => void
  /** Every file goes to this column's slot. */
  onUpload: (files: File[]) => void
}

/** Column head of the group grid: name and slot management (inputs only), plus the column's own upload. */
export default function SlotColumnHeader({ slot, slots, busy, uploading, onSlotOp, onUpload }: Props) {
  const [renaming, setRenaming] = useState(false)
  const [name, setName] = useState('')
  const output = slot === 0
  const title = output ? '输出与提示词' : slots[slot - 1]
  const label = output ? 'OUTPUT' : `INPUT ${slot}`
  // Outputs take same-name TXT as captions; inputs have no caption.
  const accept = output ? IMAGE_OR_TXT : IMAGE
  const pick = (list: FileList | File[] | null) => {
    const files = [...(list ?? [])].filter(file => accept.test(file.name))
    if (files.length) onUpload(files)
  }

  return (
    <th scope="col">
      <DropZone className="training-slot-head" disabled={uploading} onFiles={pick}>
        <small className="training-eyebrow">{label}</small>
        {renaming ? (
          <form onSubmit={e => {
            e.preventDefault()
            if (name.trim()) onSlotOp({ type: 'rename', index: slot, name: name.trim() })
            setRenaming(false)
          }}>
            <input aria-label={`输入 ${slot} 新名称`} value={name} maxLength={120} autoFocus
              onChange={e => setName(e.target.value)} />
            <button disabled={!name.trim() || busy}>确定</button>
            <button type="button" onClick={() => setRenaming(false)}>取消</button>
          </form>
        ) : <strong>{title}</strong>}
        {!output && !renaming && (
          <div className="training-segment">
            <button type="button" disabled={busy} onClick={() => { setRenaming(true); setName(title) }}>改名</button>
            <button type="button" aria-label={`左移 ${title}`} disabled={busy || slot === 1}
              title={slot === 1 ? '已是第一路输入' : undefined}
              onClick={() => onSlotOp({ type: 'move', index: slot, by: -1 })}>←</button>
            <button type="button" aria-label={`右移 ${title}`} disabled={busy || slot === slots.length}
              title={slot === slots.length ? '已是最后一路输入' : undefined}
              onClick={() => onSlotOp({ type: 'move', index: slot, by: 1 })}>→</button>
            <button type="button" aria-label={`删除 ${title}`} disabled={busy || slots.length === 1}
              title={slots.length === 1 ? '至少保留一路输入' : '还有素材的分类不能删除'}
              onClick={() => onSlotOp({ type: 'remove', index: slot })}>删除</button>
          </div>
        )}
        <div className="training-segment">
          <label className="training-file">添加素材
            <input type="file" aria-label={`上传到${title}`} multiple disabled={uploading}
              accept={output ? '.jpg,.jpeg,.png,.webp,.txt' : '.jpg,.jpeg,.png,.webp'}
              onChange={e => { pick(e.target.files); e.target.value = '' }} />
          </label>
          <label className="training-file">导入文件夹
            <input type="file" aria-label={`导入文件夹到${title}`} multiple disabled={uploading} {...{ webkitdirectory: '' }}
              onChange={e => { pick(e.target.files); e.target.value = '' }} />
          </label>
        </div>
        <small>{output ? '拖入输出图和同名 TXT' : '拖入这一路的输入图'}</small>
      </DropZone>
    </th>
  )
}
