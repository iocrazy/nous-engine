import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { errorDetail, postBatch, previewNames } from './batch'
import { NEED_PICK, type BatchContext } from './batchContext'

export default function RenameTab({ ctx }: { ctx: BatchContext }) {
  const [prefix, setPrefix] = useState('')
  const [start, setStart] = useState(1)
  const [digits, setDigits] = useState(1)
  const [conflicts, setConflicts] = useState<string[]>([])
  const ids = ctx.targets.map(sample => sample.id)
  const safeStart = Number.isInteger(start) && start >= 0 ? start : 1
  const safeDigits = Number.isInteger(digits) && digits >= 1 && digits <= 6 ? digits : 1

  const rename = useMutation({
    mutationFn: () => postBatch(ctx.datasetId, ids, { action: 'rename', prefix, start: safeStart, digits: safeDigits }),
    onMutate: () => { setConflicts([]); ctx.onFail(null) },
    onSuccess: async result => { ctx.setStatus(`已重命名 ${result.affected} 张素材`); await ctx.refresh() },
    onError: error => {
      const found = errorDetail(error).conflicts
      if (found?.length) setConflicts(found)
      ctx.onFail(error)
    },
  })

  return (
    <div className="training-batch-body">
      <div className="training-toolbar">
        <label>前缀<input value={prefix} maxLength={100} onChange={e => setPrefix(e.target.value)} /></label>
        <label>起始序号<input type="number" min={0} value={start} onChange={e => setStart(Number(e.target.value))} /></label>
        <label>位数<input type="number" min={1} max={6} value={digits} onChange={e => setDigits(Number(e.target.value))} /></label>
      </div>
      {ctx.targets.length > 0 && (
        <p>预览：{previewNames(ctx.targets.map(sample => sample.name), prefix, safeStart, safeDigits).join('、')}
          {ctx.targets.length > 3 ? ' …' : ''}</p>
      )}
      {conflicts.length > 0 && <p role="alert" className="training-error">与未选中素材重名：{conflicts.join('、')}</p>}
      <div className="training-toolbar">
        <button disabled={!ids.length || !prefix.trim() || rename.isPending} onClick={() => rename.mutate()}>
          重命名所选 {ids.length} 张</button>
        {!ids.length && <small>{ctx.needPick ?? NEED_PICK}</small>}
      </div>
    </div>
  )
}
