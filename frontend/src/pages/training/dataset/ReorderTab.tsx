import { useMutation } from '@tanstack/react-query'
import { postBatch } from './batch'
import type { BatchContext } from './batchContext'

export default function ReorderTab({ ctx }: { ctx: BatchContext }) {
  const reorder = useMutation({
    mutationFn: () => postBatch(ctx.datasetId, ctx.displayIds, { action: 'reorder' }),
    onMutate: () => ctx.onFail(null),
    onError: ctx.onFail,
    onSuccess: async () => {
      ctx.setSortMode('manual')
      ctx.setStatus('已把当前排序写成手动顺序')
      await ctx.refresh()
    },
  })
  return (
    <div className="training-batch-body">
      <p>把当前排序（整个数据集，不受文件夹和筛选影响）固定为手动顺序，训练按此顺序取图。</p>
      <button disabled={!ctx.displayIds.length || reorder.isPending} onClick={() => reorder.mutate()}>把当前排序写成手动顺序</button>
      {reorder.error && <small>如提示素材列表已变化，请刷新页面后重试。</small>}
    </div>
  )
}
