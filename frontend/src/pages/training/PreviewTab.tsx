import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import { confirmDialog } from '../../stores/confirm'
import Compare from './Compare'
import EditPreviewInputs from './EditPreviewInputs'
import LoraRow from './LoraRow'
import {
  ACTIVE, ROOT, RUN_STATUS, request, useReportError, useRuns, type LoraLibrary, type Run, type RunDetail,
} from './api'
import { MAX_EXTRAS, compareProblem, compareRequests, type CompareForm } from './comparePlan'
import { CHECKPOINT_FILE } from './launch'
import { emptyInput, syncInput, uploadCountError, withGroup, withUpload, withUploadError } from './previewInput'
import { sourceMode } from './runMode'
import { checkpointLabel, sampleName, type SamplePair } from './samples'
import { emptyLora, loraLabel } from './tester'

const SIZES = [512, 768, 1024] as const
type AlbumFilter = 'all' | 'preview' | 'test'

type Props = {
  active: boolean
  viewing: boolean
  /** The job the studio has selected: a training run seeds the form, a preview or test run is shown. */
  jobId: string
  setJobId: (id: string) => void
  setStatus: (status: string) => void
  divider: number
  pair: SamplePair | null
  setDivider: (value: number) => void
  onPick: () => void
  onError: (error: Error | null) => void
}

const isComparison = (run: Run) => run.kind === 'preview' || run.kind === 'test'
const time = (value: string | null) => value ? new Date(value).toLocaleString(undefined, {
  month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit',
}) : ''

/**
 * 效果预览: a form that compares training checkpoints (or library LoRAs) against the base model, the latest result
 * large, and every comparison in an album. Replaces the old 效果预览 and LoRA 测试 tabs.
 */
export default function PreviewTab({ active, viewing, jobId, setJobId, setStatus, divider, setDivider, pair, onPick, onError }: Props) {
  const client = useQueryClient()
  const runs = useRuns(viewing, viewing ? 4000 : false)
  const library = useQuery({
    queryKey: ['training', 'loras'], enabled: active,
    queryFn: ({ signal }) => apiFetch<LoraLibrary>(ROOT + '/loras', { signal }),
  })
  const all = runs.data ?? []
  const trainings = all.filter(run => run.kind === 'training' && run.status === 'completed')
  const editRuns = all.filter(run => run.kind === 'training' && run.mode === 'edit')
  const comparisons = all.filter(isComparison)

  const [form, setForm] = useState<CompareForm>({
    source: 'run', run: '', checkpoints: [], file: '', strength: 1, extras: [], prompt: '', seed: 42, size: 768, steps: 25,
  })
  const patch = (change: Partial<CompareForm>) => setForm(current => ({ ...current, ...change }))
  // The training run: the form's choice, else the studio's selected training run, else the newest finished one.
  const selected = all.find(run => run.id === jobId)
  const runId = form.run || (selected?.kind === 'training' && selected.status === 'completed' ? selected.id : trainings[0]?.id) || ''
  const run = all.find(item => item.id === runId)
  const detail = useQuery({
    queryKey: ['training', 'run', runId], enabled: active && Boolean(runId),
    queryFn: ({ signal }) => apiFetch<RunDetail>(ROOT + '/runs/' + runId, { signal }),
  })
  const checkpoints = (detail.data?.artifacts ?? []).filter(name => CHECKPOINT_FILE.test(name))
  // Opening a sample-grid cell ticks its checkpoint; adjusted during render so it applies once per pair.
  const [seenPair, setSeenPair] = useState(pair)
  if (pair !== seenPair) {
    setSeenPair(pair)
    if (pair) setForm(current => ({ ...current, source: 'run', run: pair.source, checkpoints: [pair.checkpoint], prompt: current.prompt || pair.prompt }))
  }
  // Until the user ticks something, the newest checkpoint is ticked.
  const ticked = form.run === runId && form.checkpoints.length ? checkpoints.filter(name => form.checkpoints.includes(name))
    : checkpoints.slice(-1)
  const effective: CompareForm = { ...form, run: runId, checkpoints: ticked }
  const edit = form.source === 'run' && run?.mode === 'edit'

  const [rawInput, setInput] = useState(() => emptyInput(runId))
  const input = syncInput(rawInput, runId)
  if (input !== rawInput) setInput(input)
  const [owner, setOwner] = useState('')
  const [ownerInput, setOwnerInput] = useState(() => emptyInput(''))
  const upload = useMutation({
    mutationFn: async ({ owner: target, files }: { owner: string; files: File[]; forFile: boolean }) => {
      const problem = uploadCountError(files.length)
      if (problem) throw new Error(problem)
      const body = new FormData()
      for (const file of files) body.append('files', file)
      return request<{ token: string }>(`/runs/${target}/preview-inputs`, 'POST', body)
    },
    onSuccess: (result, { owner: target, files, forFile }) =>
      (forFile ? setOwnerInput : setInput)(withUpload(target, result.token, files.map(file => file.name))),
    onError: (err, { owner: target, forFile }) => (forFile ? setOwnerInput : setInput)(withUploadError(target, err.message)),
  })
  const fileInputs = form.source === 'file' && owner && ownerInput.runId === owner && ownerInput.token
    ? { run: owner, token: ownerInput.token, files: ownerInput.files } : null
  const ctx = { runName: run?.name ?? '', edit, input, fileInputs, uploading: upload.isPending }
  const problem = compareProblem(effective, ctx)

  const submit = useMutation({
    mutationFn: async () => {
      const created: Run[] = []
      for (const item of compareRequests(effective, ctx)) created.push(await request<Run>(item.path, 'POST', item.body))
      return created
    },
    onSuccess: async created => {
      onPick()
      setJobId(created[0].id)
      setStatus(created.length > 1 ? `已提交 ${created.length} 组对比,会依次出图` : '')
      await client.invalidateQueries({ queryKey: ['training', 'runs'] })
    },
  })

  // The comparison on show: the studio's selection when it is one, else the newest.
  const shownId = selected && isComparison(selected) ? selected.id : comparisons[0]?.id ?? ''
  const [filter, setFilter] = useState<AlbumFilter>('all')
  const [search, setSearch] = useState('')
  const needle = search.trim().toLowerCase()
  const album = comparisons.filter(item => (filter === 'all' || item.kind === filter)
    && (!needle || `${item.name} ${item.prompt ?? ''}`.toLowerCase().includes(needle)))

  useReportError(onError, runs.error || library.error || detail.error || submit.error)
  if (!active) return null

  const sources = trainings
  return (
    <div className="training-compare-page">
      <form className="training-launch-form training-compare-form" noValidate onSubmit={e => { e.preventDefault(); if (!problem) submit.mutate() }}>
        <section className="training-launch-card" aria-label="要对比的 LoRA">
          <div className="training-card-title">
            <strong>要对比的 LoRA</strong>
            <div className="training-chips" role="radiogroup" aria-label="LoRA 来源">
              <button type="button" role="radio" aria-checked={form.source === 'run'} aria-pressed={form.source === 'run'}
                onClick={() => patch({ source: 'run' })}>训练记录</button>
              <button type="button" role="radio" aria-checked={form.source === 'file'} aria-pressed={form.source === 'file'}
                onClick={() => patch({ source: 'file' })}>LoRA 库</button>
            </div>
          </div>
          {form.source === 'run' ? (
            <>
              <label>训练任务<select value={runId} onChange={e => patch({ run: e.target.value, checkpoints: [] })}>
                {!sources.length && <option value="">还没有完成的训练</option>}
                {sources.map(item => <option key={item.id} value={item.id}>{item.name}{item.mode === 'edit' ? ' · 编辑' : ''}</option>)}
              </select></label>
              {checkpoints.length > 0 && (
                <div className="training-checkpoints" role="group" aria-label="checkpoint">
                  {checkpoints.map(name => (
                    <label key={name} className="training-check" data-on={ticked.includes(name) || undefined}>
                      <input type="checkbox" checked={ticked.includes(name)} onChange={() => patch({
                        run: runId,
                        checkpoints: ticked.includes(name) ? ticked.filter(item => item !== name) : [...ticked, name],
                      })} />{checkpointLabel(name)}
                    </label>
                  ))}
                </div>
              )}
              {runId && detail.data && !checkpoints.length && <small className="training-hint">这个任务没有 checkpoint</small>}
              {ticked.length > 1 && <small className="training-hint">勾选了 {ticked.length} 个 checkpoint,会各出一组对比</small>}
            </>
          ) : library.data && !library.data.root_configured ? (
            <p>尚未配置 ComfyUI 的 LoRA 根目录</p>
          ) : (
            <label>LoRA 文件<select value={form.file} onChange={e => patch({ file: e.target.value })}>
              <option value="">选择 LoRA 文件</option>
              {library.data?.items.map(item => <option key={item.file} value={item.file}>{item.file}</option>)}
            </select></label>
          )}
          <label>强度 {form.strength.toFixed(2)}<input type="range" min={0} max={2} step={0.05} value={form.strength}
            onChange={e => patch({ strength: e.target.valueAsNumber })} /></label>
          {form.extras.map((lora, index) => (
            <LoraRow key={index} index={index + 1} lora={lora} active={active} sources={sources} library={library.data}
              onChange={next => patch({ extras: form.extras.map((item, at) => at === index ? next : item) })}
              onRemove={() => patch({ extras: form.extras.filter((_, at) => at !== index) })} />
          ))}
          {form.extras.length < MAX_EXTRAS && <button type="button"
            onClick={() => patch({ extras: [...form.extras, emptyLora()] })}>+ 叠加 LoRA</button>}
        </section>

        <section className="training-launch-card" aria-label="出图设置">
          <div className="training-card-title"><strong>出图设置</strong>
            <small className="training-hint">底模与 LoRA 用同一提示词和种子</small></div>
          <label>提示词<textarea required rows={4} maxLength={2000} value={form.prompt}
            placeholder="写一句能体现这个 LoRA 效果的提示词" onChange={e => patch({ prompt: e.target.value })} /></label>
          <div className="training-params">
            <label>尺寸<select value={form.size} onChange={e => patch({ size: Number(e.target.value) as CompareForm['size'] })}>
              {SIZES.map(size => <option key={size} value={size}>{size}</option>)}</select></label>
            <label>步数<input type="number" min={5} max={50} value={form.steps}
              onChange={e => patch({ steps: e.target.valueAsNumber })} /></label>
            <label>种子<input type="number" min={0} max={4294967295} value={form.seed}
              onChange={e => patch({ seed: e.target.valueAsNumber })} /></label>
          </div>
          {edit && <EditPreviewInputs groups={detail.data?.groups ?? []} input={input} uploading={upload.isPending}
            onGroup={key => setInput(key ? withGroup(runId, key) : emptyInput(runId))}
            onUpload={files => upload.mutate({ owner: runId, files, forFile: false })} />}
          {form.source === 'file' && editRuns.length > 0 && (
            <details>
              <summary>上传输入图(编辑 LoRA)</summary>
              <label>输入图归属的编辑训练任务<select value={owner} disabled={upload.isPending} onChange={e => {
                setOwner(e.target.value)
                setOwnerInput(emptyInput(e.target.value))
              }}>
                <option value="">不使用输入图</option>
                {editRuns.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select></label>
              {owner && <EditPreviewInputs groups={null} input={ownerInput.runId === owner ? ownerInput : emptyInput(owner)}
                uploading={upload.isPending} onGroup={() => {}} onUpload={files => upload.mutate({ owner, files, forFile: true })} />}
            </details>
          )}
        </section>
        <div className="training-launch-bar">
          <small>{problem ?? (ticked.length > 1 && form.source === 'run' ? `${ticked.length} 组对比` : '出一组底模 / LoRA 对比')}</small>
          <button className="training-primary" disabled={Boolean(problem) || submit.isPending}>
            {submit.isPending ? '提交中…' : '生成对比'}</button>
        </div>
      </form>

      <div className="training-compare-side">
        {pair ? <PairResult pair={pair} runs={all} divider={divider} setDivider={setDivider} />
          : shownId ? <Result key={shownId} id={shownId} runs={all} viewing={viewing} divider={divider} setDivider={setDivider}
            setStatus={setStatus} />
          : (
            <section className="training-launch-card">
              <div className="training-empty">
                <strong>还没有对比</strong>
                <span>左边选好 checkpoint 和提示词,生成一组底模与 LoRA 的对比图。</span>
              </div>
            </section>
          )}
        <section className="training-launch-card" aria-label="对比相册">
          <div className="training-card-title">
            <strong>对比相册 · {comparisons.length}</strong>
            <div className="training-toolbar">
              <input type="search" aria-label="搜索对比" placeholder="名称或提示词" value={search}
                onChange={e => setSearch(e.target.value)} />
              <div className="training-chips" role="group" aria-label="相册筛选">
                {([['all', '全部'], ['preview', 'checkpoint'], ['test', 'LoRA 测试']] as const).map(([key, label]) =>
                  <button type="button" key={key} aria-pressed={filter === key} onClick={() => setFilter(key)}>{label}</button>)}
              </div>
            </div>
          </div>
          <div className="training-album">
            {album.map(item => (
              <button type="button" key={item.id} aria-pressed={!pair && item.id === shownId} data-status={item.status}
                onClick={() => { onPick(); setJobId(item.id); setStatus('') }}>
                {item.status === 'completed'
                  ? <img loading="lazy" src={`${ROOT}/runs/${item.id}/preview/lora`} alt={item.name} />
                  : <span className="training-album-state">{RUN_STATUS[item.status] ?? item.status}</span>}
                <strong>{item.name}</strong>
                <small>{item.kind === 'test' ? 'LoRA 测试' : checkpointLabel(item.checkpoint ?? '')} · {time(item.started_at)}</small>
              </button>
            ))}
            {!album.length && <p className="training-hint">{comparisons.length ? '没有符合条件的对比' : '生成的对比会出现在这里'}</p>}
          </div>
        </section>
      </div>
    </div>
  )
}

/** A sample-grid cell opened from 训练记录: the samples run's base image against one checkpoint's. */
function PairResult({ pair, runs, divider, setDivider }: {
  pair: SamplePair; runs: Run[]; divider: number; setDivider: (value: number) => void
}) {
  const name = runs.find(run => run.id === pair.source)?.name ?? ''
  return (
    <section className="training-launch-card training-result" aria-label="当前对比">
      <div className="training-card-title">
        <div className="training-page-head">
          <h2>{name} · {checkpointLabel(pair.checkpoint)}</h2>
          <small>样图 · 提示词 {pair.index + 1}:{pair.prompt}</small>
        </div>
      </div>
      <Compare base={`${ROOT}/runs/${pair.samplesRun}/samples/${sampleName(null, pair.index)}`}
        lora={`${ROOT}/runs/${pair.samplesRun}/samples/${sampleName(pair.checkpoint, pair.index)}`}
        divider={divider} setDivider={setDivider} />
    </section>
  )
}

/** One comparison large: slider or side by side, what it used, and (checkpoint previews) publishing. */
function Result({ id, runs, viewing, divider, setDivider, setStatus }: {
  id: string; runs: Run[]; viewing: boolean; divider: number; setDivider: (value: number) => void
  setStatus: (status: string) => void
}) {
  const client = useQueryClient()
  const [view, setView] = useState<'slider' | 'side'>('slider')
  const [filename, setFilename] = useState('')
  const job = useQuery({
    queryKey: ['training', 'run', id], enabled: viewing,
    queryFn: ({ signal }) => apiFetch<RunDetail>(ROOT + '/runs/' + id, { signal }),
    refetchInterval: viewing ? query => ACTIVE.includes(query.state.data?.status ?? 'queued') ? 2000 : false : false,
  })
  const cancel = useMutation({
    mutationFn: () => request<Run>(`/runs/${id}/cancel`, 'POST'),
    onSettled: () => client.invalidateQueries({ queryKey: ['training', 'run', id] }),
  })
  const publish = useMutation({
    mutationFn: () => request<{ path: string; comfy_listed: boolean }>(`/runs/${id}/publish`, 'POST', { filename }),
    onSuccess: async result => {
      setStatus(result.comfy_listed
        ? `已发布到 ${result.path}，ComfyUI 已列出该 LoRA。`
        : `已写入 ${result.path}，可在 Playground 同步 LoRA 目录。`)
      await Promise.all([
        client.invalidateQueries({ queryKey: ['training', 'run', id] }),
        client.invalidateQueries({ queryKey: ['comfy', 'loras'] }),
      ])
    },
  })
  const run = job.data
  if (!run) return <section className="training-launch-card"><p className="training-empty training-empty-small">正在加载…</p></section>
  const base = `${ROOT}/runs/${run.id}/preview/base`
  const lora = `${ROOT}/runs/${run.id}/preview/lora`
  const source = runs.find(item => item.id === run.source_run)
  return (
    <section className="training-launch-card training-result" aria-label="当前对比">
      <div className="training-card-title">
        <div className="training-page-head">
          <h2>{run.name}</h2>
          <small>
            <span className="training-status" data-status={run.status}>{RUN_STATUS[run.status] ?? run.status}</span>
            {' · '}种子 {run.seed}
            {run.kind === 'preview' && source && <> · {source.name} · {checkpointLabel(run.checkpoint ?? '')}</>}
          </small>
        </div>
        <div className="training-toolbar">
          {ACTIVE.includes(run.status) && <button type="button" disabled={cancel.isPending || run.status === 'cancelling'}
            onClick={() => cancel.mutate()}>取消</button>}
          {run.status === 'completed' && (
            <div className="training-chips" role="group" aria-label="对比方式">
              <button type="button" aria-pressed={view === 'slider'} onClick={() => setView('slider')}>滑块</button>
              <button type="button" aria-pressed={view === 'side'} onClick={() => setView('side')}>并排</button>
            </div>
          )}
        </div>
      </div>
      {run.kind === 'test' && (
        <ul className="training-lora-list" aria-label="测试的 LoRA">{(run.loras ?? []).map((item, index) =>
          <li key={index}>{loraLabel(item, runs)}</li>)}</ul>
      )}
      <p className="training-prompt">{run.prompt}</p>
      {run.error && <p role="alert" className="training-error">{run.error}</p>}
      {run.status === 'completed' ? (view === 'slider'
        ? <Compare base={base} lora={lora} divider={divider} setDivider={setDivider} />
        : (
          <div className="training-side-by-side">
            <figure><img src={base} alt="底模样图" /><figcaption>底模</figcaption></figure>
            <figure><img src={lora} alt="LoRA 样图" /><figcaption>LoRA</figcaption></figure>
          </div>
        )) : ACTIVE.includes(run.status) ? (
        <div className="training-inspector-row">
          <progress aria-label="出图进度" max={run.total_steps} value={Math.min(run.step, run.total_steps)} />
          <small>{run.step} / {run.total_steps} 张</small>
        </div>
      ) : null}
      {run.kind === 'preview' && run.status === 'completed' && (
        run.published ? <p className="training-hint">已发布到 {run.published}</p> : (
          <form className="training-toolbar" onSubmit={async e => {
            e.preventDefault()
            if (await confirmDialog({
              message: `发布 LoRA 到 qwen2.1/${filename}.safetensors？`, confirmText: '发布 LoRA',
            })) publish.mutate()
          }}>
            <label>发布这个 checkpoint<input maxLength={100} required value={filename}
              placeholder={sourceMode(run, runs) === 'edit' ? '文件名,建议以 -edit 结尾' : '文件名,如 my-style'}
              onChange={e => setFilename(e.target.value)} /></label>
            <button disabled={!filename.trim() || publish.isPending}>发布 LoRA</button>
            {publish.error && <small role="alert" className="training-error">{publish.error.message}</small>}
          </form>
        )
      )}
    </section>
  )
}
