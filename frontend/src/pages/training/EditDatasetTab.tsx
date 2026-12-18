import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { confirmDialog } from '../../stores/confirm'
import { ROOT, request, useReportError, type DatasetDetail, type Tab } from './api'
import type { BatchContext } from './dataset/batchContext'
import { errorDetail, postBatch } from './dataset/batch'
import GroupGrid from './dataset/GroupGrid'
import GroupPreview from './dataset/GroupPreview'
import { stepId, useStepKeys } from './dataset/useStepKeys'
import BatchPanel, { EDIT_INSTRUCTION } from './dataset/BatchPanel'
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
  /** The dataset cards of the left column (shared with the plain page). */
  cards: ReactNode
  /** A caption run is in flight anywhere on the page. */
  captionBusy: boolean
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
  active, detail, cards, captionBusy, picked, setPicked, onDisplayIds, setTab, setStatus, onError, onCaptionBusy, captionModel, refresh,
}: Props) {
  const client = useQueryClient()
  const datasetId = detail.id
  const slots = useMemo(() => detail.slots ?? [], [detail.slots])
  const [newSlot, setNewSlot] = useState('')
  const [pickedSampleIds, setPickedSampleIds] = useState<string[]>([])
  const [focusKey, setFocusKey] = useState('')
  const [caption, setCaption] = useState('')
  const [tools, setTools] = useState(false)
  const [filter, setFilter] = useState<'all' | 'problem' | 'uncaptioned'>('all')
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
    mutationFn: (id: string) => request(`/datasets/${datasetId}/samples/${id}`, 'PATCH', { caption }),
    onSuccess: refresh,
  })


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

  const uncaptioned = (row: typeof rows[number]) => row.cells[0].length > 0 && !row.cells[0][0].caption
  const counts = {
    all: rows.length, problem: rows.filter(row => row.problems.length > 0).length,
    uncaptioned: rows.filter(uncaptioned).length,
  }
  const shownRows = rows.filter(row =>
    filter === 'problem' ? row.problems.length > 0 : filter === 'uncaptioned' ? uncaptioned(row) : true)
  const shownKeys = shownRows.map(row => row.key)
  const focusedRow = shownRows.find(row => row.key === focusKey) ?? null
  const focusGroup = (key: string) => {
    setFocusKey(key)
    setCaption(rows.find(row => row.key === key)?.cells[0][0]?.caption ?? '')
  }
  // Always show a group on the right: the first listed one until the user picks another.
  if (!focusedRow && shownRows[0] && shownRows[0].key !== focusKey) focusGroup(shownRows[0].key)
  const output = focusedRow?.cells[0][0] ?? null
  // The output on show when an AI instruction comes back (the user may have moved on meanwhile).
  const currentOutput = useRef('')
  useEffect(() => { currentOutput.current = output?.id ?? '' })
  const position = { index: Math.max(0, shownKeys.indexOf(focusKey)), total: shownKeys.length }
  const step = (by: number) => { const key = stepId(shownKeys, focusKey, by); if (key) focusGroup(key) }

  const captionOne = useMutation({
    mutationFn: (id: string) => request(`/datasets/${datasetId}/samples/${id}/caption`, 'POST',
      { instruction: EDIT_INSTRUCTION, overwrite: true }),
    onSettled: async (_result, _error, id) => {
      await refresh()
      const fresh = client.getQueryData<DatasetDetail>(['training', 'dataset', datasetId])
      const latest = fresh?.samples.find(sample => sample.id === id)
      if (latest && latest.id === currentOutput.current) setCaption(latest.caption)
    },
  })
  const removeGroup = useMutation({
    mutationFn: (row: typeof rows[number]) => postBatch(datasetId, row.cells.flat().map(sample => sample.id), { action: 'delete' }),
    onSuccess: async (_result, row) => {
      const at = shownKeys.indexOf(row.key)
      setPicked(current => removePicked(current, [row.key]))
      focusGroup(shownKeys[at + 1] ?? shownKeys[at - 1] ?? '')
      await refresh()
    },
  })
  useReportError(onError, batchError || slotOp.error || upload.error || saveCaption.error || captionOne.error
    || removeGroup.error)
  useStepKeys(active && Boolean(focusedRow), {
    prev: () => step(-1), next: () => step(1),
    save: () => { if (output && caption !== output.caption && !saveCaption.isPending) saveCaption.mutate(output.id) },
  })

  async function captionFocused() {
    if (!output) return
    if (caption.trim() && !await confirmDialog({ message: '用 AI 生成的指令替换当前指令？', confirmText: '替换指令' })) return
    captionOne.mutate(output.id)
  }

  async function deleteFocused() {
    if (!focusedRow || !await confirmDialog({
      title: '删除这一组', message: `删除第 ${focusedRow.key} 组的 ${focusedRow.cells.flat().length} 张素材？`,
      confirmText: '删除', danger: true,
    })) return
    removeGroup.mutate(focusedRow)
  }

  const heads = [0, ...slots.map((_, i) => i + 1)].map(slot => (
    <SlotColumnHeader key={slot} slot={slot} slots={slots} busy={slotOp.isPending} uploading={upload.isPending}
      onSlotOp={op => slotOp.mutate(op)} onUpload={files => upload.mutate({ files, slot })} />
  ))

  return (
    <div className="training-dataset">
      <aside className="training-sidebar">
        {cards}
        <section className="training-side-block training-explain">
          <strong>一组 = 1 个输出 + 每路 1 个输入</strong>
          <small>按名称第一个「_」之前的部分配组:1_end.png 配 1_start_1.jpg、1_start_2.jpg。
            编辑指令写在输出图旁的同名 TXT 里。</small>
        </section>
        <section className="training-side-block" aria-label="检查">
          <div className="training-side-title"><span>检查</span></div>
          <div className="training-checks" role="group" aria-label="组筛选">
            {([['all', '全部组'], ['problem', '有问题'], ['uncaptioned', '缺指令']] as const).map(([key, label]) => (
              <button type="button" key={key} aria-pressed={filter === key} data-bad={key !== 'all' && counts[key] > 0 || undefined}
                onClick={() => setFilter(key)}><span>{label}</span><strong>{counts[key]}</strong></button>
            ))}
          </div>
        </section>
      </aside>
      <div className="training-main">
        <div className="training-page-head">
          <h2>{detail.name}</h2>
          <small>编辑模式 · {slots.length} 路输入 → 1 个输出 · {rows.length} 组 · {detail.samples.length} 份素材</small>
        </div>
        <div className="training-toolbar">
          <label className="training-file">导入文件夹(自动配对)
            <input type="file" aria-label="导入文件夹" multiple disabled={upload.isPending} {...{ webkitdirectory: '' }}
              onChange={e => {
                const files = [...(e.target.files ?? [])].filter(file => /\.(jpe?g|png|webp|txt)$/i.test(file.name))
                if (files.length) upload.mutate({ files, slot: null })
                e.target.value = ''
              }} />
          </label>
          <form className="training-inline-form" onSubmit={e => { e.preventDefault(); slotOp.mutate({ type: 'add', name: newSlot.trim() }) }}>
            <input aria-label="添加输入分类" value={newSlot} maxLength={120} disabled={slots.length >= MAX_SLOTS}
              placeholder={slots.length >= MAX_SLOTS ? `最多 ${MAX_SLOTS} 路输入` : '新输入分类,如:人物、背景'}
              onChange={e => setNewSlot(e.target.value)} />
            <button disabled={slots.length >= MAX_SLOTS || !newSlot.trim() || slotOp.isPending}>+ 添加输入</button>
          </form>
          <button type="button" aria-expanded={tools} onClick={() => setTools(value => !value)}>批量工具 · 反推 / 去重 / 改组</button>
          {detail.samples.length > 0
            ? <a className="training-button" href={`${ROOT}/datasets/${datasetId}/export`} download>导出</a>
            : <button type="button" disabled title="数据集还没有素材">导出</button>}
          <span className="training-spacer" />
          <small>已选 {pickedKeys.length} 组</small>
          <button type="button" className="training-primary" disabled={!pickedKeys.length}
            title={pickedKeys.length ? undefined : '先勾选组'} onClick={() => void trainPicked()}>用这些组训练 →</button>
        </div>
        <div className="training-tools" hidden={!tools}>
          <small>导入文件夹按一级子目录归类:output / 输出 → 输出,input_1… 或输入分类名 → 对应输入;同名 TXT 只作为输出图的描述。
            改组:按住 ⌘/Ctrl 或 Shift 点缩略图选中素材。</small>
          <SelectionBar visibleIds={shownKeys} picked={picked} pickedCount={pickedKeys.length} unit="组"
            onReplaceVisible={next => setPicked(current => replaceVisiblePicked(current, shownKeys, next))}
            onClear={() => setPicked([])} />
          <div className="training-toolbar">
            <span role="status">已点选素材 {pickedSamples.length} 张(用于改组)</span>
            <button disabled={!pickedSamples.length} onClick={() => setPickedSampleIds([])}>清空点选</button>
          </div>
          <BatchPanel ctx={ctx} captionModel={captionModel} onCaptionBusy={onCaptionBusy} edit={{
            outputs: outputsOf(rows, pickedKeys), needOutputs: pickedKeys.length ? '所选组没有输出图' : '先选择组',
            pickedSamples, clearPickedSamples: () => setPickedSampleIds([]),
          }} />
        </div>
        {upload.isPending && <p role="status">正在导入素材…</p>}
        <div className="training-list training-groups-wrap">
          {active && <GroupGrid datasetId={datasetId} rows={shownRows} heads={heads} pickedKeys={new Set(pickedKeys)}
            pickedSamples={sampleSet} focusedKey={focusKey}
            onToggleGroup={key => setPicked(current => toggle(current, key))}
            onToggleSample={id => setPickedSampleIds(current => toggle(current, id))}
            onFocus={focusGroup} />}
          {rows.length === 0 && <div className="training-empty"><strong>还没有素材</strong>
            <span>把图片拖到上面对应的列,或用「导入文件夹」按子目录一次导入。</span></div>}
          {rows.length > 0 && shownRows.length === 0 && <div className="training-empty"><span>没有符合筛选条件的组</span></div>}
        </div>
      </div>
      {focusedRow ? (
        <GroupPreview key={datasetId} datasetId={datasetId} row={focusedRow} slots={slots} caption={caption}
          setCaption={setCaption} saving={saveCaption.isPending} onSave={() => output && saveCaption.mutate(output.id)}
          captioning={captionModel ? captionOne.isPending || captionBusy : null} onCaption={() => void captionFocused()}
          deleting={removeGroup.isPending} onDelete={() => void deleteFocused()} position={position} onStep={step} />
      ) : <aside className="training-inspector training-inspector-empty"><span>选择一组查看输入和输出</span></aside>}
    </div>
  )
}
