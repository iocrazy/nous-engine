import { ROOT, type Sample } from '../api'
import { formatSize } from './format'

type Props = {
  datasetId: string
  sample: Sample
  folder: string | null
  caption: string
  setCaption: (caption: string) => void
  saving: boolean
  onSave: () => void
  /** null when the host has no caption model. */
  captioning: boolean | null
  onCaption: () => void
  deleting: boolean
  onDelete: () => void
  /** Position in the visible list, for 「3 / 120」. */
  position: { index: number; total: number }
  onStep: (by: number) => void
}

/** Right column of a plain dataset: the focused sample large, its caption, AI caption and save. */
export default function SamplePreview({
  datasetId, sample, folder, caption, setCaption, saving, onSave, captioning, onCaption, deleting, onDelete,
  position, onStep,
}: Props) {
  const dirty = caption !== sample.caption
  return (
    <aside className="training-inspector" aria-label="素材预览">
      <div className="training-inspector-head">
        <div>
          <small className="training-eyebrow">素材预览 · {position.index + 1} / {position.total}</small>
          <strong title={sample.name}>{sample.name}</strong>
          <small>{sample.width} × {sample.height} · {formatSize(sample.size)}{folder ? ` · 文件夹 ${folder}` : ''}</small>
        </div>
        <button type="button" className="training-danger" disabled={deleting} onClick={onDelete}>删除素材</button>
      </div>
      <div className="training-stage">
        <img src={`${ROOT}/datasets/${datasetId}/samples/${sample.id}`} alt={sample.name} />
        <button type="button" aria-label="上一张" disabled={position.index === 0} onClick={() => onStep(-1)}>‹</button>
        <button type="button" aria-label="下一张" disabled={position.index >= position.total - 1} onClick={() => onStep(1)}>›</button>
      </div>
      <div className="training-inspector-row">
        <strong>训练描述</strong>
        <small>{dirty ? '未保存' : sample.caption ? '已保存' : '还没有描述'}</small>
      </div>
      {sample.caption_error && <p className="training-error">上次反推失败:{sample.caption_error}</p>}
      <textarea aria-label="训练描述" rows={9} value={caption} maxLength={8000} placeholder="描述画面主体、环境、构图和光线"
        onChange={e => setCaption(e.target.value)} />
      <div className="training-inspector-actions">
        <button type="button" disabled={captioning !== false} onClick={onCaption}
          title={captioning === null ? '主机未配置反推模型' : undefined}>
          {captioning ? '反推中…' : 'AI 反推描述'}</button>
        <button type="button" className="training-primary" disabled={!dirty || saving} onClick={onSave}>保存描述</button>
      </div>
      <small className="training-hint">← → 切换素材 · ⌘S 保存</small>
    </aside>
  )
}
