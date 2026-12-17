import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  changeWorkflowSync, getComfyTemplate, getSyncState, listSavedWorkflows, previewSavedWorkflow,
  type ComfyTemplateDetail, type SyncAction,
} from '../../api/comfyTemplates'

export default function ComfyWorkflowSync({ detail, disabled, onBusy, onApplied }: {
  detail: ComfyTemplateDetail
  disabled: boolean
  onBusy: (value: boolean) => void
  onApplied: (next: ComfyTemplateDetail) => void
}) {
  const { id, revision = '' } = detail
  const [file, setFile] = useState<string>()
  const [selected, setSelected] = useState<string[]>()
  const [automatic, setAutomatic] = useState<boolean>()
  const [message, setMessage] = useState('')
  const status = useQuery({
    queryKey: ['comfy-sync', id, revision], queryFn: () => getSyncState(id), refetchInterval: 10000, retry: false,
  })
  const files = useQuery({
    queryKey: ['comfy-files', id], queryFn: () => listSavedWorkflows(id), retry: false,
  })
  const state = status.data
  const path = file ?? state?.path ?? ''
  const stale = state && state.revision !== revision
  const preview = useQuery({
    queryKey: ['comfy-preview', id, revision, path],
    queryFn: () => previewSavedWorkflow(id, revision, path),
    enabled: !!path && !stale, retry: false, refetchOnWindowFocus: false,
  })
  const fields = preview.data?.fields ?? {}
  const keys = selected ?? state?.fields ?? []
  const auto = automatic ?? state?.automatic ?? false
  const valid = keys.length > 0 && keys.every(k => fields[k] && !fields[k].blocked) && !preview.isFetching && !preview.error
  const changed = keys.filter(k => fields[k]?.current !== fields[k]?.incoming)
  const error = status.error || files.error || preview.error

  const submit = async (action: SyncAction | 'reload') => {
    onBusy(true)
    setMessage('')
    try {
      if (action !== 'reload') {
        await changeWorkflowSync(id, { action, revision, path, fields: keys, automatic: auto, digest: preview.data?.digest })
      }
      onApplied(await getComfyTemplate(id))
    } catch (e) {
      setMessage(e instanceof Error ? e.message : String(e))
      void status.refetch()
    } finally {
      onBusy(false)
    }
  }

  return (
    <section className="comfy-sync" aria-label="工作流同步">
      <div className="comfy-sync-row">
        <strong>{state?.automatic ? '自动同步中' : state?.path ? '已绑定 · 手动同步' : '绑定 ComfyUI 画布'}</strong>
        {state?.path && <span>{state.path}</span>}
        {state?.path && <button type="button" disabled={disabled || stale} onClick={() => void submit('disconnect')}>解除绑定</button>}
      </div>
      {stale && <div role="status">线上版本已更新，请先保存或放弃未提交的修改。
        <button type="button" disabled={disabled} onClick={() => void submit('reload')}>加载线上版本</button>
      </div>}
      {state?.error && <div role="status">{state.error}</div>}
      {(message || error) && <div role="alert">{message || error?.message}</div>}
      <fieldset disabled={disabled || stale || !state}>
        <div className="comfy-sync-row">
          <select aria-label="已保存的 ComfyUI 工作流" value={path} onChange={event => {
            setFile(event.target.value)
            setSelected([])
            setAutomatic(false)
            setMessage('')
          }}>
            <option value="">选择已保存的 ComfyUI 工作流…</option>
            {files.data?.map(name => <option key={name}>{name}</option>)}
          </select>
          <button type="button" onClick={() => {
            void files.refetch()
            if (path) void preview.refetch()
          }}>刷新预览</button>
        </div>
        <small>只同步勾选的未连线输入。暴露字段、图片、密钥和种子不参与同步。</small>
        {preview.isFetching && <div role="status">读取画布中…</div>}
        {preview.data && !Object.keys(fields).length && <div>没有 ID、节点类型和控件均匹配的可同步输入。</div>}
        {Object.keys(fields).length > 0 && <>
          <div className="comfy-sync-fields">
            {Object.entries(fields).map(([key, field]) => (
              <div key={key}>
                <label>
                  <input type="checkbox" disabled={!!field.blocked && !keys.includes(key)} checked={keys.includes(key)} onChange={e => setSelected(
                    e.target.checked ? [...keys, key] : keys.filter(item => item !== key)
                  )} />
                  {field.title} <code>#{key}</code>
                </label>
                <details>
                  <summary>{field.blocked ?? (field.current === field.incoming ? '一致' : '查看差异')}</summary>
                  <div><div>线上 API<pre>{String(field.current)}</pre></div><div>已保存的画布<pre>{String(field.incoming)}</pre></div></div>
                </details>
              </div>
            ))}
          </div>
          <label><input type="checkbox" checked={auto} onChange={e => setAutomatic(e.target.checked)} />
            保存后自动同步 · 每 10 秒检查一次，结构变化时暂停
          </label>
          <div className="comfy-sync-row">
            <button type="button" disabled={!valid} onClick={() => void submit('bind')}>仅保存绑定</button>
            <button type="button" disabled={!valid || !changed.length} onClick={() => void submit('apply')}>
              绑定并应用 {changed.length} 项差异
            </button>
            <small>仅保存绑定会保留线上值，从下次改动开始同步。</small>
          </div>
        </>}
        {!!state?.history.length && <details>
          <summary>同步历史 · {state.history.length} 次</summary>
          {state.history.map(entry => <div key={entry.at}>{new Date(entry.at).toLocaleString()} · {entry.fields.join('、')}</div>)}
          <button type="button" onClick={() => void submit('undo')}>撤销最近一次同步并暂停自动同步</button>
        </details>}
      </fieldset>
    </section>
  )
}
