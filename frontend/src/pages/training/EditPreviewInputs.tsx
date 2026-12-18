import type { PreviewInputState } from './previewInput'

type Props = {
  /** Group keys of the training snapshot; null = uploads only (the LoRA tester takes no group). */
  groups: string[] | null
  input: PreviewInputState
  uploading: boolean
  onGroup: (key: string) => void
  onUpload: (files: File[]) => void
}

/** 输入图 of an edit preview: a group from the training snapshot or 1–4 uploaded images, one or the other (or uploads only). */
export default function EditPreviewInputs({ groups, input, uploading, onGroup, onUpload }: Props) {
  return (
    <fieldset className="training-preview-inputs">
      <legend>{groups ? '输入图（二选一）' : '输入图'}</legend>
      {groups && <>
        <label>该任务的样本组<select value={input.group} disabled={uploading} onChange={e => onGroup(e.target.value)}>
          <option value="">（未选择）</option>
          {groups.map(key => <option key={key} value={key}>组 {key}</option>)}
        </select></label>
        {!groups.length && <small>该任务快照里没有样本组，只能上传输入图</small>}
      </>}
      <label className="training-file">上传输入图（1–4 张）
        <input type="file" aria-label="上传输入图" accept="image/png,image/jpeg,image/webp" multiple disabled={uploading}
          onChange={e => {
            const files = [...(e.target.files ?? [])]
            e.target.value = ''
            if (files.length) onUpload(files)
          }} />
      </label>
      {uploading && <small role="status">正在上传输入图…</small>}
      {input.token && <small>已上传：{input.files.join('、')}（按此顺序作为输入 1…n）</small>}
      {input.error && <small role="alert" className="training-error">输入图上传失败：{input.error}</small>}
    </fieldset>
  )
}
