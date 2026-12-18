import { useEffect, useMemo, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { confirmDialog } from '../../stores/confirm'
import { apiFetch } from '../../api/client'
import GalleryImagePicker from '../../components/playground/GalleryImagePicker'
import {
  ROOT, request, useDatasetDetail, useReportError, type Dataset, type DatasetMode, type Folder, type Tab,
} from './api'
import EditDatasetTab from './EditDatasetTab'
import BatchPanel from './dataset/BatchPanel'
import type { BatchContext } from './dataset/batchContext'
import { errorDetail, postBatch } from './dataset/batch'
import DatasetCards, { CreateDatasetForm } from './dataset/DatasetCards'
import DropZone from './dataset/DropZone'
import SamplePreview from './dataset/SamplePreview'
import { stepId, useStepKeys } from './dataset/useStepKeys'
import { IMAGE_INSTRUCTION } from './dataset/CaptionRunTab'
import { captionSidecar, planImport } from './dataset/importPlan'
import FolderList from './dataset/FolderList'
import type { ViewMode } from './dataset/format'
import SampleList from './dataset/SampleList'
import SelectionBar from './dataset/SelectionBar'
import {
  orderPickedForLaunch, removePicked, replaceVisiblePicked, sortSamples, type SortMode,
} from './dataset/selection'

type CaptionFilter = 'all' | 'labeled' | 'empty' | 'failed'

type Props = {
  active: boolean
  datasetId: string
  setDatasetId: (id: string) => void
  picked: string[]
  setPicked: (update: string[] | ((current: string[]) => string[])) => void
  /** Reports every sample id in the current sort order, so the shell can order the launch selection. */
  onDisplayIds: (ids: string[]) => void
  setTab: (tab: Tab) => void
  setStatus: (status: string) => void
  onError: (error: Error | null) => void
}

export default function DatasetTab({
  active, datasetId, setDatasetId, picked, setPicked, onDisplayIds, setTab, setStatus, onError,
}: Props) {
  const client = useQueryClient()
  const [search, setSearch] = useState('')
  const [captionFilter, setCaptionFilter] = useState<CaptionFilter>('all')
  const [sortMode, setSortMode] = useState<SortMode>('manual')
  const [view, setView] = useState<ViewMode>('list')
  const [tools, setTools] = useState(false)
  const [folderId, setFolderId] = useState('')
  const [sampleId, setSampleId] = useState('')
  const [caption, setCaption] = useState('')
  const [captionBusy, setCaptionBusy] = useState(false)
  const [batchError, setBatchError] = useState<Error | null>(null)
  const [folderImport, setFolderImport] = useState(true)
  const [editError, setEditError] = useState<Error | null>(null)
  const [picker, setPicker] = useState(false)

  const datasets = useQuery({
    queryKey: ['training', 'datasets'], queryFn: () => apiFetch<Dataset[]>(ROOT + '/datasets'),
  })
  const dataset = useDatasetDetail(datasetId)
  // The list already knows the mode, so a plain dataset renders at once; unknown (just created) renders nothing yet.
  const mode = dataset.data?.mode ?? datasets.data?.find(item => item.id === datasetId)?.mode
  const edit = mode === 'edit'
  const captionModel = useQuery({
    queryKey: ['training', 'caption-model'], enabled: active,
    queryFn: () => apiFetch<{ model: string | null }>(ROOT + '/caption-model'),
  })

  const refreshDataset = (id: string) => Promise.all([
    client.invalidateQueries({ queryKey: ['training', 'datasets'] }),
    client.invalidateQueries({ queryKey: ['training', 'dataset', id] }),
  ])

  const changeDataset = (id: string) => {
    setDatasetId(id)
    setPicked([])
    setBatchError(null)
    setSampleId('')
    setCaption('')
    setFolderId('')
  }

  const makeDataset = useMutation({
    mutationFn: ({ name, mode }: { name: string; mode: DatasetMode }) => request<Dataset>('/datasets', 'POST', { name, mode }),
    onSuccess: async (result) => {
      changeDataset(result.id)
      await refreshDataset(result.id)
    },
  })

  const upload = useMutation({
    mutationFn: async ({ id, files, origin, subfolders, folders: existingFolders }: {
      id: string; files: File[]; origin: 'gallery' | 'upload'; subfolders: boolean; folders: Folder[]
    }) => {
      const { items, unmatched } = planImport(files, subfolders)
      if (items.length === 0) throw new Error('请选择图片，或同时选择图片和同名 TXT')
      const errors: string[] = []
      // Reuse folders by name, create the missing ones once before any upload.
      const folderIds = new Map(existingFolders.map(folder => [folder.name, folder.id]))
      const failedFolders = new Set<string>()
      for (const name of new Set(items.flatMap(item => item.folder ? [item.folder] : []))) {
        if (folderIds.has(name)) continue
        try {
          folderIds.set(name, (await request<Folder>(`/datasets/${id}/folders`, 'POST', { name })).id)
        } catch (err) {
          failedFolders.add(name)
          errors.push(`文件夹「${name}」· ${(err as Error).message}`)
        }
      }
      let completed = 0
      let duplicates = 0
      for (const { image, caption, folder } of items) {
        if (folder && failedFolders.has(folder)) {
          errors.push(`${image.name} · 文件夹「${folder}」创建失败，已跳过`)
          continue
        }
        try {
          const form = new FormData()
          form.set('file', image)
          form.set('caption', await captionSidecar(caption))
          form.set('origin', origin)
          if (folder) form.set('folder_id', folderIds.get(folder)!)
          await request(`/datasets/${id}/samples`, 'POST', form)
          completed++
        } catch (err) {
          if (errorDetail(err).duplicate_of) duplicates++
          else errors.push(`${image.name} · ${(err as Error).message}`)
        }
      }
      return [
        `已添加 ${completed} 张图片`,
        ...(duplicates ? [`跳过 ${duplicates} 张重复`] : []),
        ...(unmatched.length ? [`未配对 TXT · ${unmatched.join('、')}`] : []),
        ...errors,
      ].join('\n')
    },
    onSuccess: setStatus,
    onSettled: async (_result, _error, variable) => refreshDataset(variable.id),
  })

  const folderOp = useMutation({
    mutationFn: ({ method, id, name }: { method: 'POST' | 'PATCH' | 'DELETE'; id?: string; name?: string }) =>
      request(`/datasets/${datasetId}/folders${id ? '/' + id : ''}`, method, name === undefined ? undefined : { name }),
    onSettled: () => refreshDataset(datasetId),
  })

  async function removeFolder(folder: Folder) {
    if (!await confirmDialog({
      title: '删除文件夹', message: `删除文件夹「${folder.name}」？其中 ${folder.count} 张素材会保留，只是不再属于任何文件夹。`,
      confirmText: '删除文件夹', danger: true,
    })) return
    if (folderId === folder.id) setFolderId('')
    folderOp.mutate({ method: 'DELETE', id: folder.id })
  }

  const saveCaption = useMutation({
    mutationFn: () => request(`/datasets/${datasetId}/samples/${sampleId}`, 'PATCH', { caption }),
    onSuccess: () => refreshDataset(datasetId),
  })

  const samples = useMemo(() => dataset.data?.samples ?? [], [dataset.data])
  const folders = dataset.data?.folders ?? []
  const effectiveFolder = folders.some(folder => folder.id === folderId) ? folderId : ''
  const visibleSamples = useMemo(() => sortSamples(samples, sortMode).filter(sample => {
    if (effectiveFolder && sample.folder_id !== effectiveFolder) return false
    const needle = search.trim().toLowerCase()
    if (needle && !sample.name.toLowerCase().includes(needle) && !sample.caption.toLowerCase().includes(needle)) return false
    if (captionFilter === 'labeled') return Boolean(sample.caption)
    if (captionFilter === 'empty') return !sample.caption
    if (captionFilter === 'failed') return Boolean(sample.caption_error)
    return true
  }), [samples, sortMode, effectiveFolder, search, captionFilter])
  const visibleIds = visibleSamples.map(sample => sample.id)
  const displayIds = useMemo(() => sortSamples(samples, sortMode).map(sample => sample.id), [samples, sortMode])
  // An edit dataset reports its group keys itself.
  useEffect(() => { if (mode === 'image') onDisplayIds(displayIds) }, [mode, displayIds, onDisplayIds])
  const targetIds = orderPickedForLaunch(displayIds, picked)
  const pickedCount = targetIds.length
  const pickedSet = useMemo(() => new Set(picked), [picked])
  const byId = new Map(samples.map(sample => [sample.id, sample]))
  const batchContext: BatchContext = {
    datasetId, samples, folders, active, displayIds, setPicked, setStatus, setSortMode,
    dropPicked: ids => setPicked(current => removePicked(current, ids)),
    targets: targetIds.flatMap(id => byId.get(id) ?? []),
    refresh: () => refreshDataset(datasetId), onFail: setBatchError,
  }
  const focused = samples.find(item => item.id === sampleId)

  function toggleSample(id: string) {
    setPicked(current => current.includes(id) ? current.filter(item => item !== id) : [...current, id])
  }

  const replaceVisible = (next: string[]) => setPicked(current => replaceVisiblePicked(current, visibleIds, next))

  function trainPicked() {
    setPicked(targetIds)
    setTab('发起训练')
  }

  // The sample on show when an AI caption comes back (the user may have moved on meanwhile).
  const currentSample = useRef('')
  useEffect(() => { currentSample.current = sampleId })
  const focusSample = (sample: { id: string; caption: string } | undefined) => {
    setSampleId(sample?.id ?? '')
    setCaption(sample?.caption ?? '')
  }
  // Something is always on show: the first dataset once the list loads, the first listed sample once it has any.
  const firstDataset = datasets.data?.[0]?.id
  useEffect(() => { if (!datasetId && firstDataset) changeDataset(firstDataset) }, [datasetId, firstDataset]) // eslint-disable-line react-hooks/exhaustive-deps, react-hooks/set-state-in-effect -- the shell owns datasetId
  const shownFocus = visibleSamples.find(sample => sample.id === sampleId)
  // The focused sample left the list (filter, delete, another dataset): show the first listed one instead.
  if (mode === 'image' && !shownFocus && visibleSamples[0] && visibleSamples[0].id !== sampleId) focusSample(visibleSamples[0])
  const position = { index: Math.max(0, visibleIds.indexOf(sampleId)), total: visibleIds.length }
  const step = (by: number) => focusSample(byId.get(stepId(visibleIds, sampleId, by)))

  const captionOne = useMutation({
    mutationFn: (id: string) => request<{ state: 'saved' | 'skipped' }>(`/datasets/${datasetId}/samples/${id}/caption`,
      'POST', { instruction: IMAGE_INSTRUCTION, overwrite: true }),
    onSettled: async (_result, _error, id) => {
      await refreshDataset(datasetId)
      const fresh = client.getQueryData<{ samples: { id: string; caption: string }[] }>(['training', 'dataset', datasetId])
      if (id === currentSample.current) setCaption(fresh?.samples.find(sample => sample.id === id)?.caption ?? '')
    },
  })
  const removeSample = useMutation({
    mutationFn: (id: string) => postBatch(datasetId, [id], { action: 'delete' }),
    onSuccess: async (_result, id) => {
      const at = visibleIds.indexOf(id)
      const next = visibleIds[at + 1] ?? visibleIds[at - 1]
      setPicked(current => removePicked(current, [id]))
      focusSample(next ? byId.get(next) : undefined)
      await refreshDataset(datasetId)
    },
  })
  // A batch failure is the newest thing the user did; it wins over older upload / folder errors.
  useReportError(onError, datasets.error || dataset.error || batchError || editError || makeDataset.error
    || upload.error || saveCaption.error || folderOp.error
    || captionOne.error || removeSample.error)
  useStepKeys(active && mode === 'image' && Boolean(focused), {
    prev: () => step(-1), next: () => step(1),
    save: () => { if (focused && caption !== focused.caption && !saveCaption.isPending) saveCaption.mutate() },
  })

  async function captionFocused() {
    if (!focused) return
    if (caption.trim() && !await confirmDialog({ message: '用 AI 反推的描述替换当前描述？', confirmText: '替换描述' })) return
    captionOne.mutate(focused.id)
  }

  async function deleteFocused() {
    if (!focused || !await confirmDialog({
      title: '删除素材', message: `删除「${focused.name}」？图片和描述会一起删除。`, confirmText: '删除', danger: true,
    })) return
    removeSample.mutate(focused.id)
  }

  const cards = (
    <DatasetCards datasets={datasets.data} datasetId={datasetId} busy={captionBusy} creating={makeDataset.isPending}
      onSelect={changeDataset} onCreate={(name, mode) => makeDataset.mutateAsync({ name, mode })} />
  )
  const counts = {
    all: samples.length, labeled: samples.filter(sample => sample.caption).length,
    empty: samples.filter(sample => !sample.caption).length, failed: samples.filter(sample => sample.caption_error).length,
  }
  const folderName = focused?.folder_id ? folders.find(folder => folder.id === focused.folder_id)?.name ?? null : null
  const importFiles = (files: File[], subfolders = false) =>
    upload.mutate({ id: datasetId, files, origin: 'upload', subfolders, folders })

  if (datasets.data && datasets.data.length === 0) {
    return (
      <section className="training-welcome">
        <h2>先建一个数据集</h2>
        <p>数据集是一次训练要用的素材。<strong>普通</strong>数据集是图片加描述,用来训练风格或角色;
          <strong>编辑</strong>数据集是一组组「输入图 → 输出图」,用来训练图像编辑。</p>
        <CreateDatasetForm busy={captionBusy} creating={makeDataset.isPending}
          onCreate={(name, mode) => makeDataset.mutateAsync({ name, mode })} />
      </section>
    )
  }

  return (
    <>
      {datasetId && edit && dataset.data ? (
        <EditDatasetTab key={datasetId} active={active} detail={dataset.data} cards={cards} picked={picked}
          setPicked={setPicked} onDisplayIds={onDisplayIds} setTab={setTab} setStatus={setStatus} onError={setEditError}
          captionBusy={captionBusy} onCaptionBusy={setCaptionBusy} captionModel={captionModel.data?.model ?? null}
          refresh={() => refreshDataset(datasetId)} />
      ) : (
        <div className="training-dataset">
          <aside className="training-sidebar">
            {cards}
            {mode === 'image' && <>
              <FolderList folders={folders} total={samples.length} selected={effectiveFolder}
                busy={folderOp.isPending} onSelect={setFolderId}
                onCreate={name => folderOp.mutate({ method: 'POST', name })}
                onRename={(id, name) => folderOp.mutate({ method: 'PATCH', id, name })}
                onDelete={folder => void removeFolder(folder)} />
              <section className="training-side-block" aria-label="查找与排序">
                <div className="training-side-title"><span>查找与排序</span></div>
                <label>名称或描述<input type="search" value={search} placeholder="输入部分文字即可筛选"
                  onChange={e => setSearch(e.target.value)} /></label>
                <div className="training-chips" role="group" aria-label="描述筛选">
                  {([['all', '全部'], ['labeled', '有描述'], ['empty', '无描述'], ['failed', '反推失败']] as const).map(([key, label]) => (
                    <button type="button" key={key} aria-pressed={captionFilter === key}
                      onClick={() => setCaptionFilter(key)}>{label} {counts[key]}</button>
                  ))}
                </div>
                <label>排序<select value={sortMode} onChange={e => setSortMode(e.target.value as SortMode)}>
                  <option value="manual">手动</option>
                  <option value="name">名称</option>
                  <option value="imported">导入时间</option>
                </select></label>
              </section>
            </>}
          </aside>
          {mode === 'image' && dataset.data ? (
            <>
              <div className="training-main">
                <div className="training-page-head">
                  <h2>{dataset.data.name}</h2>
                  <small>普通模式 · 图片 + 描述 · {samples.length} 张 · {counts.labeled} 张已有描述</small>
                </div>
                <div className="training-toolbar">
                  <label className="training-file">上传图片与同名 TXT
                    <input type="file" aria-label="导入图片和同名 TXT" accept=".jpg,.jpeg,.png,.webp,.txt" multiple
                      disabled={upload.isPending}
                      onChange={e => {
                        const files = [...(e.target.files ?? [])]
                        if (files.length) importFiles(files)
                        e.target.value = ''
                      }} />
                  </label>
                  <label className="training-file">导入文件夹
                    <input type="file" aria-label="导入文件夹" multiple disabled={upload.isPending} {...{ webkitdirectory: '' }}
                      onChange={e => {
                        const files = [...(e.target.files ?? [])].filter(file => /\.(jpe?g|png|webp|txt)$/i.test(file.name))
                        if (files.length) importFiles(files, folderImport)
                        e.target.value = ''
                      }} />
                  </label>
                  <button type="button" disabled={upload.isPending} onClick={() => setPicker(true)}>从图库添加</button>
                  <button type="button" aria-expanded={tools} onClick={() => setTools(value => !value)}>
                    批量工具 · 反推 / 重命名 / 去重</button>
                  {samples.length > 0
                    ? <a className="training-button" href={`${ROOT}/datasets/${datasetId}/export`} download>导出</a>
                    : <button type="button" disabled>导出</button>}
                  <span className="training-spacer" />
                  <div className="training-segment" role="group" aria-label="视图">
                    <button type="button" aria-pressed={view === 'list'} onClick={() => setView('list')}>列表</button>
                    <button type="button" aria-pressed={view === 'grid'} onClick={() => setView('grid')}>网格</button>
                  </div>
                  <small>已选 {pickedCount}</small>
                  <button type="button" className="training-primary" disabled={!pickedCount} onClick={trainPicked}
                    title={pickedCount ? undefined : '先勾选素材'}>用这些素材训练 →</button>
                </div>
                <div className="training-tools" hidden={!tools}>
                  <label className="training-check"><input type="checkbox" checked={folderImport}
                    onChange={e => setFolderImport(e.target.checked)} />导入文件夹时把一级子目录作为文件夹</label>
                  <SelectionBar visibleIds={visibleIds} picked={picked} pickedCount={pickedCount}
                    onReplaceVisible={replaceVisible} onClear={() => setPicked([])} />
                  <BatchPanel ctx={batchContext} captionModel={captionModel.data?.model ?? null} onCaptionBusy={setCaptionBusy} />
                </div>
                {upload.isPending && <p role="status">正在导入素材…</p>}
                <DropZone className="training-list" disabled={upload.isPending} onFiles={files => importFiles(files)}>
                  {samples.length === 0 ? (
                    <div className="training-empty">
                      <strong>把图片拖到这里</strong>
                      <span>同名 TXT 会作为描述一起导入;也可以用上面的「上传」或「导入文件夹」。</span>
                    </div>
                  ) : visibleSamples.length === 0 ? (
                    <div className="training-empty"><span>没有符合筛选条件的素材</span></div>
                  ) : active && (
                    <SampleList datasetId={datasetId} samples={visibleSamples} view={view} picked={pickedSet}
                      focusedId={sampleId} onToggle={toggleSample} onFocus={focusSample}
                      onPickAll={all => replaceVisible(all ? visibleIds : [])} />
                  )}
                </DropZone>
              </div>
              {focused && shownFocus ? (
                <SamplePreview datasetId={datasetId} sample={focused} folder={folderName} caption={caption}
                  setCaption={setCaption} saving={saveCaption.isPending} onSave={() => saveCaption.mutate()}
                  captioning={captionModel.data?.model ? captionOne.isPending || captionBusy : null}
                  onCaption={() => void captionFocused()} deleting={removeSample.isPending}
                  onDelete={() => void deleteFocused()} position={position} onStep={step} />
              ) : <aside className="training-inspector training-inspector-empty"><span>选择一张素材查看大图和描述</span></aside>}
            </>
          ) : <div className="training-main"><p className="training-empty">正在加载数据集…</p></div>}
        </div>
      )}
      {active && picker && (
        <GalleryImagePicker destination={dataset.data?.name ?? '训练数据集'} onClose={() => setPicker(false)}
          onSelect={blob => {
            setPicker(false)
            upload.mutate({
              id: datasetId, files: [new File([blob], 'gallery-image', { type: blob.type })], origin: 'gallery',
              subfolders: false, folders,
            })
          }} />
      )}
    </>
  )
}
