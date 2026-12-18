import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import type { Sample } from '../api'
import { postBatch } from './batch'
import type { BatchContext } from './batchContext'

/** Edit datasets: move the clicked samples (not the picked groups) into another group, or back to the derived one. */
export default function RegroupTab({ ctx, samples, onDone }: {
  ctx: BatchContext
  /** Samples picked by clicking their thumbnails. */
  samples: Sample[]
  onDone: () => void
}) {
  const [key, setKey] = useState('')
  const ids = samples.map(sample => sample.id)
  const regroup = useMutation({
    mutationFn: (groupKey: string | null) => postBatch(ctx.datasetId, ids, { action: 'regroup', group_key: groupKey }),
    onMutate: () => ctx.onFail(null),
    onError: ctx.onFail,
    onSuccess: async (result, groupKey) => {
      ctx.setStatus(groupKey === null ? `已把 ${result.affected} 张素材恢复自动分组` : `已把 ${result.affected} 张素材改到组 ${groupKey}`)
      onDone()
      await ctx.refresh()
    },
  })

  return (
    <div className="training-batch-body">
      <p>改组只作用于在表格里点选的素材（已点选 {ids.length} 张），不作用于勾选的组。</p>
      <div className="training-toolbar">
        <label>目标组键<input value={key} maxLength={255} placeholder="例如 12" onChange={e => setKey(e.target.value)} /></label>
        <button disabled={!ids.length || !key.trim() || regroup.isPending} onClick={() => regroup.mutate(key.trim())}>
          改到该组</button>
        <button disabled={!ids.length || regroup.isPending} onClick={() => regroup.mutate(null)}>恢复自动分组</button>
        {!ids.length && <small>先点击缩略图选择素材</small>}
        {ids.length > 0 && !key.trim() && <small>填写目标组键后才能改组</small>}
      </div>
    </div>
  )
}
