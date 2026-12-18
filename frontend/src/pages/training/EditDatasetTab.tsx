import { useEffect, useMemo, useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { confirmDialog } from '../../stores/confirm'
import { ROOT, request, useReportError, type DatasetDetail, type Sample, type Tab } from './api'
import BatchPanel from './dataset/BatchPanel'
import type { BatchContext } from './dataset/batchContext'
import { errorDetail } from './dataset/batch'
import GroupGrid from './dataset/GroupGrid'
import {
  blockedSummary, emptiedKeys, groupRows, keysOfSamples, outputsOf, samplesOf, slotsUpdate, splitTrainable,
  type SlotOp,
} from './dataset/groups'
import { captionSidecar, planEditImport } from './dataset/importPlan'
import SelectionBar from './dataset/SelectionBar'
import SlotColumnHeader from './dataset/SlotColumnHeader'
import { orderPickedForLaunch, removePicked, replaceVisiblePicked } from './dataset/selection'

const MAX_SLOTS = 4
const toggle = (list: string[], id: string) => list.includes(id) ? list.filter(item => item !== id) : [...list, id]

type Props = {
  active: boolean
  detail: DatasetDetail
  /** Group keys picked for training and the batch tools. */
  picked: string[]
  setPicked: (update: string[] | ((current: string[]) => string[])) => void
  /** Reports every group key in display order. */
  onDisplayIds: (keys: string[]) => void
  setTab: (tab: Tab) => void
  setStatus: (status: string) => void
  onError: (error: Error | null) => void
  onCaptionBusy: (busy: boolean) => void
  captionModel: string | null
  refresh: () => Promise<unknown>
}

/** Edit dataset page: input slots as columns, groups as rows. Mounted per dataset (keyed by id). */
export default function EditDatasetTab({
  active, detail, picked, setPicked, onDisplayIds, setTab, setStatus, onError, onCaptionBusy, captionModel, refresh,
}: Props) {
  const datasetId = detail.id
  const slots = useMemo(() => detail.slots ?? [], [detail.slots])
  const [newSlot, setNewSlot] = useState('')
  const [pickedSampleIds, setPickedSampleIds] = useState<string[]>([])
  const [focusId, setFocusId] = useState('')
  const [caption, setCaption] = useState('')
  const [batchError, setBatchError] = useState<Error | null>(null)

  const rows = useMemo(() => groupRows(detail.groups ?? [], detail.samples, slots.length),
    [detail.groups, detail.samples, slots.length])
  const keys = useMemo(() => rows.map(row => row.key), [rows])
  useEffect(() => onDisplayIds(keys), [keys, onDisplayIds])
  const pickedKeys = orderPickedForLaunch(keys, picked)
  const sampleSet = new Set(pickedSampleIds)
  const pickedSamples = detail.samples.filter(sample => sampleSet.has(sample.id))

  const slotOp = useMutation({
    mutationFn: (op: SlotOp) => request(`/datasets/${datasetId}/slots`, 'PUT', { slots: slotsUpdate(slots, op) }),
    onSuccess: (_result, op) => { if (op.type === 'add') setNewSlot('') },
    onSettled: refresh,
  })

  const upload = useMutation({
    mutationFn: async ({ files, slot }: { files: File[]; slot: number | null }) => {
      const { items, skipped, unmatched } = planEditImport(files, slots, slot)
      if (items.length === 0) {
        throw new Error(skipped
          ? `没有可归类的图片：一级子目录需命名为 output、输出、input_1… 或输入分类名（跳过 ${skipped} 个文件）`
          : '请选择图片')
      }
      const errors: string[] = []
      let completed = 0
      let duplicates = 0
      for (const item of items) {
        try {
          const form = new FormData()
          form.set('file', item.image)
          form.set('caption', await captionSidecar(item.caption))
          form.set('origin', 'upload')
          form.set('slot', String(item.slot))
          await request(`/datasets/${datasetId}/samples`, 'POST', form)
          completed++
        } catch (err) {
          if (errorDetail(err).duplicate_of) duplicates++
          else errors.push(`${item.image.name} · ${(err as Error).message}`)
        }
      }
      return [
        `已添加 ${completed} 张图片`,
        ...(duplicates ? [`跳过 ${duplicates} 张重复`] : []),
        ...(skipped ? [`跳过 ${skipped} 个无法归类的文件`] : []),
        ...(unmatched.length ? [`未配对 TXT · ${unmatched.join('、')}`] : []),
        ...errors,
      ].join('\n')
    },
    onSuccess: setStatus,
    onSettled: refresh,
  })

  const saveCaption = useMutation({
    mutationFn: () => request(`/datasets/${datasetId}/samples/${focusId}`, 'PATCH', { caption }),
    onSuccess: refresh,
  })

  useReportError(onError, batchError || slotOp.error || upload.error || saveCaption.error)

  const ctx: BatchContext = {
    datasetId, samples: detail.samples, folders: detail.folders, active,
    displayIds: detail.samples.map(sample => sample.id), setStatus, setSortMode: () => undefined,
    // The shared tabs speak sample ids; the shell's selection holds group keys.
    setPicked: ids => setPicked(keysOfSamples(rows, ids)),
    dropPicked: ids => {
      setPicked(current => removePicked(current, emptiedKeys(rows, ids)))
      setPickedSampleIds(current => removePicked(current, ids))
    },
    targets: samplesOf(rows, pickedKeys), needPick: '先选择组', refresh, onFail: setBatchError,
  }
  const focused = detail.samples.find(sample => sample.id === focusId && sample.slot === 0)

  async function trainPicked() {
    const { trainable, blocked } = splitTrainable(rows, pickedKeys)
    if (blocked.length) {
      if (!trainable.length) {
        setStatus(`所选组都不能训练：\n${blockedSummary(blocked)}`)
        return
      }
      if (!await confirmDialog({
        title: '部分组不能训练', confirmText: `只带 ${trainable.length} 组可训练的`,
        message: `以下 ${blocked.length} 组不能训练：\n${blockedSummary(blocked)}\n\n只带其余 ${trainable.length} 组去发起训练？`,
      })) return
    }
    setPicked(trainable)
    setTab('发起训练')
  }

  const heads = [0, ...slots.map((_, i) => i + 1)].map(slot => (
    <SlotColumnHeader key={slot} slot={slot} slots={slots} busy={slotOp.isPending} uploading={upload.isPending}
      onSlotOp={op => slotOp.mutate(op)} onUpload={files => upload.mutate({ files, slot })} />
  ))

  return (
    <>
      <div className="training-toolbar">
        <strong>编辑模式 · {slots.length} 路输入 → 单输出 · {rows.length} 组</strong>
        <form onSubmit={e => { e.preventDefault(); slotOp.mutate({ type: 'add', name: newSlot.trim() }) }}>
          <label>添加输入分类<input value={newSlot} maxLength={120} disabled={slots.length >= MAX_SLOTS}
            onChange={e => setNewSlot(e.target.value)} /></label>
          <button disabled={slots.length >= MAX_SLOTS || !newSlot.trim() || slotOp.isPending}>添加</button>
          {slots.length >= MAX_SLOTS && <small>最多 {MAX_SLOTS} 路输入</small>}
        </form>
        <label className="training-file">导入文件夹
          <input type="file" aria-label="导入文件夹" multiple disabled={upload.isPending} {...{ webkitdirectory: '' }}
            onChange={e => {
              const files = [...(e.target.files ?? [])].filter(file => /\.(jpe?g|png|webp|txt)$/i.test(file.name))
              if (files.length) upload.mutate({ files, slot: null })
              e.target.value = ''
            }} />
        </label>
        {detail.samples.length > 0
          ? <a className="training-button" href={`${ROOT}/datasets/${datasetId}/export`} download>导出数据集</a>
          : <button disabled title="数据集还没有素材">导出数据集</button>}
        <button className="training-primary" disabled={!pickedKeys.length} title={pickedKeys.length ? undefined : '先选择组'}
          onClick={() => void trainPicked()}>训练数据集 →</button>
      </div>
      <p><small>导入文件夹按一级子目录归类：output / 输出 → 输出，input_1… 或输入分类名 → 对应输入；同名 TXT 只作为输出图的描述。
        按名称第一个「_」之前的部分配组。</small></p>
      <BatchPanel ctx={ctx} captionModel={captionModel} onCaptionBusy={onCaptionBusy} edit={{
        outputs: outputsOf(rows, pickedKeys), needOutputs: pickedKeys.length ? '所选组没有输出图' : '先选择组',
        pickedSamples, clearPickedSamples: () => setPickedSampleIds([]),
      }} />
      {upload.isPending && <p role="status">正在导入素材…</p>}
      <SelectionBar visibleIds={keys} picked={picked} pickedCount={pickedKeys.length} unit="组"
        onReplaceVisible={next => setPicked(current => replaceVisiblePicked(current, keys, next))}
        onClear={() => setPicked([])} />
      <div className="training-toolbar">
        <span role="status">已点选素材 {pickedSamples.length} 张（用于改组）</span>
        <button disabled={!pickedSamples.length} onClick={() => setPickedSampleIds([])}>清空点选</button>
      </div>
      <div className="training-split">
        <div className="training-groups-wrap">
          {active && <GroupGrid datasetId={datasetId} rows={rows} heads={heads} pickedKeys={new Set(pickedKeys)}
            pickedSamples={sampleSet} focusedId={focusId}
            onToggleGroup={key => setPicked(current => toggle(current, key))}
            onToggleSample={id => setPickedSampleIds(current => toggle(current, id))}
            onFocus={(sample: Sample) => { setFocusId(sample.id); setCaption(sample.caption) }} />}
          {rows.length === 0 && <p>还没有素材：在列头上传，或用「导入文件夹」按子目录导入。</p>}
        </div>
        {focused && (
          <aside className="training-panel">
            <h2>{focused.name}</h2>
            <label>编辑指令<textarea rows={8} value={caption} maxLength={8000} onChange={e => setCaption(e.target.value)} /></label>
            <button disabled={saveCaption.isPending} onClick={() => saveCaption.mutate()}>保存描述</button>
          </aside>
        )}
      </div>
    </>
  )
}
