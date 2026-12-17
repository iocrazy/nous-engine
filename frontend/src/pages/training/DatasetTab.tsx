import { useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { confirmDialog } from '../../stores/confirm'
import { apiFetch } from '../../api/client'
import GalleryImagePicker from '../../components/playground/GalleryImagePicker'
import { ROOT, request, useDatasetDetail, useReportError, type Dataset, type Folder, type Tab } from './api'
import FolderList from './dataset/FolderList'
import type { ViewMode } from './dataset/format'
import SampleList from './dataset/SampleList'
import SelectionBar from './dataset/SelectionBar'
import { sortSamples, type SortMode } from './dataset/selection'

type CaptionFilter = 'all' | 'labeled' | 'empty' | 'failed'

async function captionSidecar(file: File | undefined) {
  if (!file) return ''
  if (file.size > 32 * 1024) throw new Error(`${file.name} 超过 TXT 大小限制`)
  return (await file.text()).trim()
}

type Props = {
  active: boolean
  datasetId: string
  setDatasetId: (id: string) => void
  picked: string[]
  setPicked: (update: string[] | ((current: string[]) => string[])) => void
  setTab: (tab: Tab) => void
  setStatus: (status: string) => void
  onError: (error: Error | null) => void
}

export default function DatasetTab({ active, datasetId, setDatasetId, picked, setPicked, setTab, setStatus, onError }: Props) {
  const client = useQueryClient()
  const [search, setSearch] = useState('')
  const [captionFilter, setCaptionFilter] = useState<CaptionFilter>('all')
  const [sortMode, setSortMode] = useState<SortMode>('manual')
  const [view, setView] = useState<ViewMode>('grid')
  const [folderId, setFolderId] = useState('')
  const [sampleId, setSampleId] = useState('')
  const [caption, setCaption] = useState('')
  const [captionPrompt, setCaptionPrompt] = useState('描述画面主体、环境、构图和光线，输出适用于图片训练的简洁描述。')
  const [replaceCaptions, setReplaceCaptions] = useState(false)
  const [captionFailures, setCaptionFailures] = useState<string[]>([])
  const [datasetName, setDatasetName] = useState('')
  const [picker, setPicker] = useState(false)

  const datasets = useQuery({
    queryKey: ['training', 'datasets'], queryFn: () => apiFetch<Dataset[]>(ROOT + '/datasets'),
  })
  const dataset = useDatasetDetail(datasetId)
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
    setCaptionFailures([])
    setSampleId('')
    setCaption('')
    setFolderId('')
  }

  const makeDataset = useMutation({
    mutationFn: () => request<Dataset>('/datasets', 'POST', { name: datasetName }),
    onSuccess: async (result) => {
      changeDataset(result.id)
      setDatasetName('')
      await refreshDataset(result.id)
    },
  })

  const upload = useMutation({
    mutationFn: async ({ id, files, origin }: { id: string; files: File[]; origin: 'gallery' | 'upload' }) => {
      const txt = new Map(files.filter(f => /\.txt$/i.test(f.name)).map(f => [f.name.slice(0, -4), f]))
      const images = files.filter(f => !/\.txt$/i.test(f.name))
      if (images.length === 0) throw new Error('请选择图片，或同时选择图片和同名 TXT')
      const used = new Set<string>()
      const errors: string[] = []
      let completed = 0
      for (const image of images) {
        try {
          const stem = image.name.replace(/\.[^.]+$/, '')
          const form = new FormData()
          form.set('file', image)
          form.set('caption', await captionSidecar(txt.get(stem)))
          form.set('origin', origin)
          await request(`/datasets/${id}/samples`, 'POST', form)
          completed++
          used.add(stem)
        } catch (err) {
          errors.push(`${image.name} · ${(err as Error).message}`)
        }
      }
      const unmatched = [...txt.keys()].filter(name => !used.has(name)).map(name => `${name}.txt`)
      return [
        `已添加 ${completed} 张图片`,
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

  const captionBatch = useMutation({
    mutationFn: async ({ id, ids }: { id: string; ids: string[] }) => {
      const failed: string[] = []
      let done = 0
      let skipped = 0
      for (const sample of ids) {
        try {
          const response = await request<{ state: 'saved' | 'skipped' }>(
            `/datasets/${id}/samples/${sample}/caption`, 'POST',
            { instruction: captionPrompt, overwrite: replaceCaptions },
          )
          if (response.state === 'saved') done++
          else skipped++
        } catch {
          failed.push(sample)
        }
        setStatus(`已标注 ${done} · 跳过 ${skipped} · 失败 ${failed.length} / ${ids.length} 张`)
      }
      return failed
    },
    onSuccess: setCaptionFailures,
    onSettled: async (_result, _error, variables) => refreshDataset(variables.id),
  })

  async function requestCaptions(ids: string[]) {
    if (replaceCaptions && !await confirmDialog({
      message: `重新生成所选 ${ids.length} 张素材的描述？`, confirmText: '覆盖描述',
    })) return
    captionBatch.mutate({ id: datasetId, ids })
  }

  useReportError(onError, datasets.error || dataset.error || makeDataset.error || upload.error || saveCaption.error || folderOp.error)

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
  const existing = new Set(samples.map(sample => sample.id))
  const pickedCount = picked.filter(id => existing.has(id)).length
  const focused = samples.find(item => item.id === sampleId)

  function toggleSample(id: string) {
    setPicked(current => current.includes(id) ? current.filter(item => item !== id) : [...current, id])
  }

  // Replace the picked state of the visible samples; picked ids outside the view stay as they are.
  function replaceVisible(next: string[]) {
    const keep = new Set(next)
    const shown = new Set(visibleIds)
    setPicked(current => [...current.filter(id => !shown.has(id)), ...visibleIds.filter(id => keep.has(id))])
  }

  function trainPicked() {
    const keep = new Set(picked)
    setPicked(sortSamples(samples, sortMode).map(sample => sample.id).filter(id => keep.has(id)))
    setTab('发起训练')
  }

  return (
    <>
      <div className="training-toolbar">
        <label>数据集
          <select value={datasetId} disabled={captionBatch.isPending} onChange={e => changeDataset(e.target.value)}>
            <option value="">选择数据集</option>
            {datasets.data?.map(item => <option key={item.id} value={item.id}>{item.name} · {item.count} 张</option>)}
          </select>
        </label>
        <form onSubmit={e => { e.preventDefault(); makeDataset.mutate() }}>
          <label>新建数据集<input value={datasetName} maxLength={120} onChange={e => setDatasetName(e.target.value)} /></label>
          <button disabled={!datasetName.trim() || makeDataset.isPending || captionBatch.isPending}>创建</button>
        </form>
      </div>
      {datasetId && (
        <>
          <div className="training-toolbar">
            <label>导入图片和同名 TXT
              <input type="file" accept=".jpg,.jpeg,.png,.webp,.txt" multiple disabled={upload.isPending}
                onChange={e => {
                  const files = [...(e.target.files ?? [])]
                  if (files.length) upload.mutate({ id: datasetId, files, origin: 'upload' })
                  e.target.value = ''
                }} />
            </label>
            <button disabled={upload.isPending} onClick={() => setPicker(true)}>从图库添加</button>
            <button className="training-primary" disabled={!pickedCount} onClick={trainPicked}>
              训练所选素材 →
            </button>
          </div>
          {captionModel.data?.model && (
            <details className="training-panel">
              <summary>AI 批量标注 · {captionModel.data.model}</summary>
              <label>描述指令<textarea value={captionPrompt} maxLength={1200} disabled={captionBatch.isPending}
                onChange={e => setCaptionPrompt(e.target.value)} /></label>
              <label className="training-check"><input type="checkbox" checked={replaceCaptions} disabled={captionBatch.isPending}
                onChange={e => setReplaceCaptions(e.target.checked)} />覆盖已有描述</label>
              <div className="training-toolbar">
                <button disabled={!picked.length || !captionPrompt.trim() || captionBatch.isPending}
                  onClick={() => void requestCaptions(picked)}>标注所选素材</button>
                {captionFailures.length > 0 && <button disabled={captionBatch.isPending || !captionPrompt.trim()}
                  onClick={() => void requestCaptions(captionFailures)}>重试失败的 {captionFailures.length} 张</button>}
              </div>
            </details>
          )}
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
                {active && <SampleList datasetId={datasetId} samples={visibleSamples} view={view} picked={picked}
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
            upload.mutate({ id: datasetId, files: [new File([blob], 'gallery-image', { type: blob.type })], origin: 'gallery' })
          }} />
      )}
    </>
  )
}
