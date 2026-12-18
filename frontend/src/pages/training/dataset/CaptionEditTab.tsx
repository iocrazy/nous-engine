import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { postBatch } from './batch'
import { NEED_PICK, type BatchContext } from './batchContext'

export default function CaptionEditTab({ ctx }: { ctx: BatchContext }) {
  const [prefix, setPrefix] = useState('')
  const [suffix, setSuffix] = useState('')
  const [find, setFind] = useState('')
  const [replace, setReplace] = useState('')
  const ids = ctx.targets.map(sample => sample.id)
  const valid = Boolean(prefix || suffix || find) && (!replace || Boolean(find))

  const edit = useMutation({
    mutationFn: () => postBatch(ctx.datasetId, ids, { action: 'caption_edit', prefix, suffix, find, replace }),
    onMutate: () => ctx.onFail(null),
    onError: ctx.onFail,
    onSuccess: async result => { ctx.setStatus(`已修改 ${result.affected} 份素材的描述`); await ctx.refresh() },
  })

  return (
    <div className="training-batch-body">
      <div className="training-toolbar">
        <label>前缀<input value={prefix} placeholder="可填触发词" onChange={e => setPrefix(e.target.value)} /></label>
        <label>后缀<input value={suffix} onChange={e => setSuffix(e.target.value)} /></label>
        <label>查找<input value={find} onChange={e => setFind(e.target.value)} /></label>
        <label>替换为<input value={replace} onChange={e => setReplace(e.target.value)} /></label>
      </div>
      {replace && !find && <small className="training-error">填写替换内容时必须同时填写查找内容</small>}
      <div className="training-toolbar">
        <span>将修改 {ids.length} 份素材</span>
        <button disabled={!ids.length || !valid || edit.isPending} onClick={() => edit.mutate()}>应用到所选素材</button>
        {!ids.length && <small>{ctx.needPick ?? NEED_PICK}</small>}
      </div>
    </div>
  )
}
