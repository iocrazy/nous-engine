import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { request, useRunConfig, type Run, type RunDetail } from './api'

export const NOTES_MAX = 4000

function Block({ title, value, empty }: { title: string; value: unknown; empty: string }) {
  const [copied, setCopied] = useState('')
  const text = value == null ? '' : JSON.stringify(value, null, 2)
  return (
    <details>
      <summary>{title}</summary>
      {text ? (
        <>
          <pre className="training-config">{text}</pre>
          <div className="training-toolbar">
            <button type="button" onClick={() => navigator.clipboard.writeText(text)
              .then(() => setCopied('已复制'), () => setCopied('复制失败，请手动选中复制'))}>复制</button>
            {copied && <small role="status">{copied}</small>}
          </div>
        </>
      ) : <p>{empty}</p>}
    </details>
  )
}

type Props = { run: RunDetail; viewing: boolean }

/**
 * 提交参数 / 训练器实际参数 (read-only, folded) and the run's 备注, saved when the box loses focus. Render it with
 * `key={run.id}`: the draft starts from the run's notes.
 */
export default function RunConfig({ run, viewing }: Props) {
  const client = useQueryClient()
  const config = useRunConfig(run, viewing)
  const saved = run.notes ?? ''
  const [draft, setDraft] = useState(saved)
  const save = useMutation({
    mutationFn: (notes: string) => request<Run>(`/runs/${run.id}`, 'PATCH', { notes }),
    onSuccess: async () => {
      await Promise.all([
        client.invalidateQueries({ queryKey: ['training', 'run', run.id] }),
        client.invalidateQueries({ queryKey: ['training', 'runs'] }),
      ])
    },
  })
  const tooLong = draft.length > NOTES_MAX

  return (
    <div className="training-run-config">
      <label>备注<textarea value={draft} rows={3} placeholder="记录这次训练的目的、观察或结论"
        onChange={e => { setDraft(e.target.value); save.reset() }}
        onBlur={() => { if (draft !== saved && !tooLong) save.mutate(draft) }} /></label>
      {tooLong && <small role="alert" className="training-error">备注最多 {NOTES_MAX} 个字符，当前 {draft.length}</small>}
      {save.isPending && <small role="status">正在保存备注…</small>}
      {save.isSuccess && <small role="status">备注已保存</small>}
      {save.error && <small role="alert" className="training-error">备注保存失败：{save.error.message}</small>}
      {config.error && <small role="alert" className="training-error">读取参数失败：{config.error.message}</small>}
      <Block title="提交参数" value={config.data?.spec} empty={config.isLoading ? '加载中…' : '暂无'} />
      <Block title="训练器实际参数" value={config.data?.arguments}
        empty={config.isLoading ? '加载中…' : run.kind === 'training' ? '训练器尚未写出参数文件' : '该任务不经过训练器'} />
    </div>
  )
}
