import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { confirmDialog } from '../../../stores/confirm'
import { ROOT, request } from '../api'
import { defaultDedupeChecked, postBatch } from './batch'
import type { BatchContext } from './batchContext'

export default function DedupeTab({ ctx, edit = false }: { ctx: BatchContext; edit?: boolean }) {
  const [groups, setGroups] = useState<string[][] | null>(null)
  const [checked, setChecked] = useState<Set<string>>(new Set())
  const byId = new Map(ctx.samples.map(sample => [sample.id, sample]))
  // Samples may vanish between the search and now; a group needs two survivors to still be a group.
  const live = (groups ?? []).map(group => group.filter(id => byId.has(id))).filter(group => group.length >= 2)

  const search = useMutation({
    mutationFn: () => request<{ groups: string[][] }>(`/datasets/${ctx.datasetId}/duplicates`, 'GET'),
    onMutate: () => ctx.onFail(null),
    onError: ctx.onFail,
    onSuccess: result => {
      setGroups(result.groups)
      setChecked(defaultDedupeChecked(result.groups, edit))
    },
  })
  const remove = useMutation({
    mutationFn: (ids: string[]) => postBatch(ctx.datasetId, ids, { action: 'delete' }),
    onMutate: () => ctx.onFail(null),
    onError: ctx.onFail,
    onSuccess: async (result, ids) => {
      setGroups(null)
      ctx.dropPicked(ids)
      ctx.setStatus(`已删除 ${result.affected} 张相似素材`)
      await ctx.refresh()
    },
  })

  const ids = live.flat().filter(id => checked.has(id))
  function toggle(id: string) {
    setChecked(current => {
      const next = new Set(current)
      if (!next.delete(id)) next.add(id)
      return next
    })
  }
  async function confirmRemove() {
    if (await confirmDialog({
      title: '删除相似素材', danger: true, confirmText: '删除素材',
      message: `删除所勾选的 ${ids.length} 张素材？已用于训练的素材文件会保留给历史任务。`,
    })) remove.mutate(ids)
  }

  return (
    <div className="training-batch-body">
      <div className="training-toolbar">
        <button disabled={search.isPending} onClick={() => search.mutate()}>查找相似</button>
        {groups && <span>{live.length ? `${live.length} 组相似素材` : '没有找到相似素材'}</span>}
        {live.length > 0 && (
          <button disabled={!ids.length || remove.isPending} onClick={() => void confirmRemove()}>删除所勾选（{ids.length}）</button>
        )}
      </div>
      {edit && <small>编辑数据集里同一张输入图可被多组共用,删除会让对应组缺输入</small>}
      {ctx.active && live.map((group, index) => (
        <div key={group.join()} className="training-dupes" role="group" aria-label={`相似组 ${index + 1}`}>
          {group.map(id => {
            const sample = byId.get(id)!
            return (
              <label key={id} className="training-dupe">
                <img loading="lazy" src={`${ROOT}/datasets/${ctx.datasetId}/samples/${id}`} alt={sample.name} />
                <span><input type="checkbox" checked={checked.has(id)} onChange={() => toggle(id)} />{sample.name}</span>
              </label>
            )
          })}
        </div>
      ))}
    </div>
  )
}
