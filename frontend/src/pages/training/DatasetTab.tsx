import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { confirmDialog } from '../../stores/confirm'
import { apiFetch } from '../../api/client'
import GalleryImagePicker from '../../components/playground/GalleryImagePicker'
import { ROOT, request, useDatasetDetail, useReportError, type Dataset, type Tab } from './api'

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
  const [captionFilter, setCaptionFilter] = useState('all')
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

  useReportError(onError, datasets.error || dataset.error || makeDataset.error || upload.error || saveCaption.error)

  const samples = dataset.data?.samples ?? []
  const visibleSamples = samples.filter(sample => {
    const matches = sample.name.toLowerCase().includes(search.trim().toLowerCase())
    return matches && (captionFilter === 'all' || Boolean(sample.caption) === (captionFilter === 'labeled'))
  })
  const focused = samples.find(item => item.id === sampleId)

  function toggleSample(id: string) {
    setPicked(current => current.includes(id) ? current.filter(item => item !== id) : [...current, id])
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
            <label>搜索素材<input type="search" value={search} onChange={e => setSearch(e.target.value)} /></label>
            <label>标注状态<select value={captionFilter} onChange={e => setCaptionFilter(e.target.value)}>
              <option value="all">全部</option>
              <option value="labeled">已标注</option>
              <option value="empty">待标注</option>
            </select></label>
            <button disabled={!visibleSamples.length} onClick={() =>
              setPicked(current => [...new Set([...current, ...visibleSamples.map(sample => sample.id)])])
            }>全选当前结果</button>
            <button disabled={!picked.length} onClick={() => setPicked([])}>清空选择</button>
            <button className="training-primary" disabled={!picked.length} onClick={() => setTab('发起训练')}>
              训练所选素材 · {picked.length} 张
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
          <div className="training-split">
            <div className="training-grid">
              {active && visibleSamples.map(sample => (
                <article key={sample.id} className="training-card">
                  <button type="button" onClick={() => { setSampleId(sample.id); setCaption(sample.caption) }}>
                    <img loading="lazy" src={`${ROOT}/datasets/${datasetId}/samples/${sample.id}`} alt={sample.name} />
                  </button>
                  <label><input type="checkbox" checked={picked.includes(sample.id)} onChange={() => toggleSample(sample.id)} />
                    {sample.name}</label>
                  <small>{sample.caption ? '已标注' : '待标注'}</small>
                </article>
              ))}
            </div>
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
