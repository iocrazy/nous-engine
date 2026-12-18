import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { confirmDialog } from '../../../stores/confirm'
import { postBatch } from './batch'
import { NEED_PICK, type BatchContext } from './batchContext'

const NO_FOLDER = '__none__'

/** `move: false` hides moving into folders (edit datasets have no folder view). */
export default function OrganizeTab({ ctx, move: canMove = true }: { ctx: BatchContext; move?: boolean }) {
  const [target, setTarget] = useState('')
  const ids = ctx.targets.map(sample => sample.id)
  const options = { onMutate: () => ctx.onFail(null), onError: ctx.onFail }

  const move = useMutation({
    ...options,
    mutationFn: () => postBatch(ctx.datasetId, ids, { action: 'move', folder_id: target === NO_FOLDER ? null : target }),
    onSuccess: async result => { ctx.setStatus(`已移动 ${result.affected} 张素材`); await ctx.refresh() },
  })
  const remove = useMutation({
    ...options,
    mutationFn: () => postBatch(ctx.datasetId, ids, { action: 'delete' }),
    onSuccess: async result => {
      ctx.dropPicked(ids)
      ctx.setStatus(`已删除 ${result.affected} 张素材`)
      await ctx.refresh()
    },
  })

  async function confirmDelete() {
    if (await confirmDialog({
      title: '删除素材', danger: true, confirmText: '删除素材',
      message: `删除所选 ${ids.length} 张素材？已用于训练的素材文件会保留给历史任务。`,
    })) remove.mutate()
  }

  return (
    <div className="training-batch-body">
      <div className="training-toolbar">
        {canMove && (
          <>
            <label>移入文件夹
              <select value={target} onChange={e => setTarget(e.target.value)}>
                <option value="">选择目标</option>
                <option value={NO_FOLDER}>移出文件夹</option>
                {ctx.folders.map(folder => <option key={folder.id} value={folder.id}>{folder.name}</option>)}
              </select>
            </label>
            <button disabled={!ids.length || !target || move.isPending} onClick={() => move.mutate()}>移动所选 {ids.length} 张</button>
          </>
        )}
        <button disabled={!ids.length || remove.isPending} onClick={() => void confirmDelete()}>删除所选</button>
        {!ids.length && <small>{ctx.needPick ?? NEED_PICK}</small>}
      </div>
    </div>
  )
}
