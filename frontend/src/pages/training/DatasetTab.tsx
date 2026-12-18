import { useEffect, useMemo, useState } from 'react'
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
import { errorDetail } from './dataset/batch'
import DatasetPicker from './dataset/DatasetPicker'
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
  const [view, setView] = useState<ViewMode>('grid')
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

  // A batch failure is the newest thing the user did; it wins over older upload / folder errors.
  useReportError(onError, datasets.error || dataset.error || batchError || editError || makeDataset.error
    || upload.error || saveCaption.error || folderOp.error)

  const samples = useMemo(() => dataset.data?.samples ?? [], [dataset.data])
  const folders = dataset.data?.folders ?? []
  const effectiveFolder = folders.some(folder => folder.id === folderId) ? folderId : ''
  const visibleSamples = useMemo(() => sortSamples(samples, sortMode).filter(sample => {
    if (effectiveFolder && sample.folder_id !== effectiveFolder) return false
    if (!sample.name.toLowerCase().includes(search.trim().toLowerCase())) return false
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

  return (
    <>
      <DatasetPicker datasets={datasets.data} datasetId={datasetId} busy={captionBusy} creating={makeDataset.isPending}
        onSelect={changeDataset} onCreate={(name, mode) => makeDataset.mutateAsync({ name, mode })} />
      {datasetId && edit && dataset.data && (
        <EditDatasetTab key={datasetId} active={active} detail={dataset.data} picked={picked} setPicked={setPicked}
          onDisplayIds={onDisplayIds} setTab={setTab} setStatus={setStatus} onError={setEditError}
          onCaptionBusy={setCaptionBusy} captionModel={captionModel.data?.model ?? null}
          refresh={() => refreshDataset(datasetId)} />
      )}
      {datasetId && mode === 'image' && (
        <>
          <div className="training-toolbar">
            <label className="training-file">导入图片和同名 TXT
              <input type="file" aria-label="导入图片和同名 TXT" accept=".jpg,.jpeg,.png,.webp,.txt" multiple disabled={upload.isPending}
                onChange={e => {
                  const files = [...(e.target.files ?? [])]
                  if (files.length) upload.mutate({ id: datasetId, files, origin: 'upload', subfolders: false, folders })
                  e.target.value = ''
                }} />
            </label>
            <label className="training-file">导入文件夹
              <input type="file" aria-label="导入文件夹" multiple disabled={upload.isPending} {...{ webkitdirectory: '' }}
                onChange={e => {
                  const files = [...(e.target.files ?? [])].filter(file => /\.(jpe?g|png|webp|txt)$/i.test(file.name))
                  if (files.length) upload.mutate({ id: datasetId, files, origin: 'upload', subfolders: folderImport, folders })
                  e.target.value = ''
                }} />
            </label>
            <label className="training-check"><input type="checkbox" checked={folderImport}
              onChange={e => setFolderImport(e.target.checked)} />把一级子目录作为文件夹</label>
            <button disabled={upload.isPending} onClick={() => setPicker(true)}>从图库添加</button>
            {samples.length > 0
              ? <a className="training-button" href={`${ROOT}/datasets/${datasetId}/export`} download>导出数据集</a>
              : <button disabled>导出数据集</button>}
            <button className="training-primary" disabled={!pickedCount} onClick={trainPicked}>
              训练所选素材 →
            </button>
          </div>
          <BatchPanel ctx={batchContext} captionModel={captionModel.data?.model ?? null} onCaptionBusy={setCaptionBusy} />
          {upload.isPending && <p role="status">正在导入素材…</p>}
          <div className="training-dataset">
            <aside className="training-sidebar">
              <FolderList folders={folders} total={samples.length} selected={effectiveFolder}
                busy={folderOp.isPending} onSelect={setFolderId}
                onCreate={name => folderOp.mutate({ method: 'POST', name })}
                onRename={(id, name) => folderOp.mutate({ method: 'PATCH', id, name })}
                onDelete={folder => void removeFolder(folder)} />
              <label>搜索素材<input type="search" value={search} onChange={e => setSearch(e.target.value)} /></label>
              <div className="training-segment" role="group" aria-label="描述筛选">
                {([['all', '全部'], ['labeled', '有描述'], ['empty', '无描述'], ['failed', '反推失败']] as const).map(([key, label]) => (
                  <button type="button" key={key} aria-pressed={captionFilter === key}
                    onClick={() => setCaptionFilter(key)}>{label}</button>
                ))}
              </div>
              <label>排序<select value={sortMode} onChange={e => setSortMode(e.target.value as SortMode)}>
                <option value="manual">手动</option>
                <option value="name">名称</option>
                <option value="imported">导入时间</option>
              </select></label>
              <div className="training-segment" role="group" aria-label="视图">
                <button type="button" aria-pressed={view === 'grid'} onClick={() => setView('grid')}>网格</button>
                <button type="button" aria-pressed={view === 'list'} onClick={() => setView('list')}>列表</button>
              </div>
            </aside>
            <div className="training-main">
              <SelectionBar visibleIds={visibleIds} picked={picked} pickedCount={pickedCount}
                onReplaceVisible={replaceVisible} onClear={() => setPicked([])} />
              <div className="training-split">
                {active && <SampleList datasetId={datasetId} samples={visibleSamples} view={view} picked={pickedSet}
                  focusedId={sampleId} onToggle={toggleSample}
                  onFocus={sample => { setSampleId(sample.id); setCaption(sample.caption) }} />}
                {focused && (
                  <aside className="training-panel">
                    <h2>{focused.name}</h2>
                    <p>{focused.width} × {focused.height}</p>
                    <label>训练描述<textarea rows={8} value={caption} maxLength={8000}
                      onChange={e => setCaption(e.target.value)} /></label>
                    <button disabled={saveCaption.isPending} onClick={() => saveCaption.mutate()}>保存描述</button>
                  </aside>
                )}
              </div>
            </div>
          </div>
        </>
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
