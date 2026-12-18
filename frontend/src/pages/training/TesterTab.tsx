import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import Compare from './Compare'
import EditPreviewInputs from './EditPreviewInputs'
import {
  ROOT, RUN_STATUS, request, useReportError, useRuns, type LoraLibrary, type Run, type RunDetail,
} from './api'
import { CHECKPOINT_FILE } from './launch'
import { emptyInput, uploadCountError, withUpload, withUploadError } from './previewInput'
import { checkpointLabel } from './samples'
import { MAX_LORAS, emptyLora, loraLabel, testBody, testProblem, type TesterForm, type TesterLora } from './tester'

const SIZES = [512, 768, 1024] as const
const RECENT = 20

type RowProps = {
  index: number
  lora: TesterLora
  active: boolean
  sources: Run[]
  library: LoraLibrary | undefined
  onChange: (lora: TesterLora) => void
  onRemove: (() => void) | null
}

/** One LoRA: a checkpoint of a finished training run or a library file, and its strength. */
function LoraRow({ index, lora, active, sources, library, onChange, onRemove }: RowProps) {
  const detail = useQuery({
    queryKey: ['training', 'run', lora.run], enabled: active && lora.source === 'run' && Boolean(lora.run),
    queryFn: ({ signal }) => apiFetch<RunDetail>(ROOT + '/runs/' + lora.run, { signal }),
  })
  const checkpoints = (detail.data?.artifacts ?? []).filter(name => CHECKPOINT_FILE.test(name))
  const patch = (change: Partial<TesterLora>) => onChange({ ...lora, ...change })
  return (
    <fieldset className="training-tester-lora">
      <legend>LoRA {index + 1}</legend>
      <div className="training-segment">
        <label className="training-check"><input type="radio" name={`tester-source-${index}`}
          checked={lora.source === 'run'} onChange={() => patch({ source: 'run' })} />训练任务</label>
        <label className="training-check"><input type="radio" name={`tester-source-${index}`}
          checked={lora.source === 'file'} onChange={() => patch({ source: 'file' })} />LoRA 库</label>
      </div>
      {lora.source === 'run' ? (
        <div className="training-params">
          <label>训练任务<select value={lora.run} onChange={e => patch({ run: e.target.value, checkpoint: '' })}>
            <option value="">选择训练任务</option>
            {sources.map(run => <option key={run.id} value={run.id}>{run.name}</option>)}
          </select></label>
          <label>Checkpoint<select value={lora.checkpoint} disabled={!lora.run}
            onChange={e => patch({ checkpoint: e.target.value })}>
            <option value="">选择 checkpoint</option>
            {checkpoints.map(name => <option key={name} value={name}>{checkpointLabel(name)}</option>)}
          </select></label>
        </div>
      ) : library && !library.root_configured ? (
        <p>尚未配置 ComfyUI 的 LoRA 根目录</p>
      ) : (
        <label>LoRA 文件<select value={lora.file} onChange={e => patch({ file: e.target.value })}>
          <option value="">选择 LoRA 文件</option>
          {library?.items.map(item => <option key={item.file} value={item.file}>{item.file}</option>)}
        </select></label>
      )}
      <label>强度 {lora.strength.toFixed(2)}<input type="range" min={0} max={2} step={0.05} value={lora.strength}
        onChange={e => patch({ strength: e.target.valueAsNumber })} /></label>
      {onRemove && <button type="button" onClick={onRemove}>移除</button>}
    </fieldset>
  )
}

type Props = {
  active: boolean
  onError: (error: Error | null) => void
}

/** LoRA 测试: stack 1–3 LoRAs (training checkpoints or library files) with strengths onto the base model. */
export default function TesterTab({ active, onError }: Props) {
  const client = useQueryClient()
  const [form, setForm] = useState<Omit<TesterForm, 'inputs'>>({
    name: '', loras: [emptyLora()], prompt: '', seed: 42, size: 768, steps: 25,
  })
  // Uploaded input images, kept under the edit training run chosen as their owner ('' = no inputs).
  const [owner, setOwner] = useState('')
  const [input, setInput] = useState(() => emptyInput(''))
  const [selected, setSelected] = useState('')
  const [divider, setDivider] = useState(50)

  const runs = useRuns(active, active ? 4000 : false)
  const library = useQuery({
    queryKey: ['training', 'loras'], enabled: active,
    queryFn: ({ signal }) => apiFetch<LoraLibrary>(ROOT + '/loras', { signal }),
  })
  const all = runs.data ?? []
  const sources = all.filter(run => run.kind === 'training' && run.status === 'completed')
  const editRuns = all.filter(run => run.kind === 'training' && run.mode === 'edit')
  const tests = all.filter(run => run.kind === 'test').slice(0, RECENT)
  const shown = tests.find(run => run.id === selected) ?? null

  const upload = useMutation({
    mutationFn: async ({ runId, files }: { runId: string; files: File[] }) => {
      const problem = uploadCountError(files.length)
      if (problem) throw new Error(problem)
      const body = new FormData()
      for (const file of files) body.append('files', file)
      return request<{ token: string }>(`/runs/${runId}/preview-inputs`, 'POST', body)
    },
    onSuccess: (result, { runId, files }) => setInput(withUpload(runId, result.token, files.map(file => file.name))),
    onError: (err, { runId }) => setInput(withUploadError(runId, err.message)),
  })
  // An upload that finishes for an owner no longer chosen is dropped.
  const inputs = owner && input.runId === owner && input.token
    ? { run: owner, token: input.token, files: input.files } : null
  const uploading = upload.isPending

  const submit = useMutation({
    mutationFn: () => request<Run>('/tests', 'POST', testBody({ ...form, inputs })),
    onSuccess: async (result) => {
      setSelected(result.id)
      setDivider(50)
      await client.invalidateQueries({ queryKey: ['training', 'runs'] })
    },
  })
  useReportError(onError, runs.error || library.error || submit.error)
  const problem = testProblem(form) ?? (uploading ? '正在上传输入图' : null)
  const setLora = (index: number, lora: TesterLora) =>
    setForm(current => ({ ...current, loras: current.loras.map((item, at) => at === index ? lora : item) }))
  if (!active) return null

  return (
    <div className="training-split">
      <form className="training-panel" onSubmit={e => { e.preventDefault(); if (!problem) submit.mutate() }}>
        <h2>LoRA 测试</h2>
        <p>同一提示词与种子，分别生成底模与叠加所选 LoRA 的图片。</p>
        {form.loras.map((lora, index) => (
          <LoraRow key={index} index={index} lora={lora} active={active} sources={sources} library={library.data}
            onChange={next => setLora(index, next)}
            onRemove={form.loras.length > 1
              ? () => setForm(current => ({ ...current, loras: current.loras.filter((_, at) => at !== index) }))
              : null} />
        ))}
        {form.loras.length < MAX_LORAS && <button type="button"
          onClick={() => setForm(current => ({ ...current, loras: [...current.loras, emptyLora()] }))}>添加 LoRA</button>}
        <label>任务名称<input value={form.name} maxLength={120} placeholder="LoRA 测试"
          onChange={e => setForm(current => ({ ...current, name: e.target.value }))} /></label>
        <label>提示词<textarea required maxLength={2000} value={form.prompt}
          onChange={e => setForm(current => ({ ...current, prompt: e.target.value }))} /></label>
        <div className="training-params">
          <label>种子<input required type="number" min={0} max={4294967295} value={form.seed}
            onChange={e => setForm(current => ({ ...current, seed: e.target.valueAsNumber }))} /></label>
          <label>尺寸<select value={form.size}
            onChange={e => setForm(current => ({ ...current, size: Number(e.target.value) as TesterForm['size'] }))}>
            {SIZES.map(size => <option key={size} value={size}>{size}</option>)}
          </select></label>
          <label>步数<input required type="number" min={5} max={50} value={form.steps}
            onChange={e => setForm(current => ({ ...current, steps: e.target.valueAsNumber }))} /></label>
        </div>
        <details>
          <summary>上传输入图（编辑 LoRA）</summary>
          <label>输入图归属的编辑训练任务<select value={owner} disabled={uploading} onChange={e => {
            setOwner(e.target.value)
            setInput(emptyInput(e.target.value))
          }}>
            <option value="">不使用输入图</option>
            {editRuns.map(run => <option key={run.id} value={run.id}>{run.name}</option>)}
          </select></label>
          {owner && <EditPreviewInputs groups={null} input={input.runId === owner ? input : emptyInput(owner)}
            uploading={uploading} onGroup={() => {}} onUpload={files => upload.mutate({ runId: owner, files })} />}
        </details>
        <div className="training-toolbar">
          <button className="training-primary" disabled={Boolean(problem) || submit.isPending}>生成对比</button>
          {problem && <small>{problem}</small>}
        </div>
      </form>

      <section className="training-panel">
        <h2>最近的测试</h2>
        {!tests.length && !runs.isLoading && <p>暂无测试任务</p>}
        <div className="training-segment">
          {tests.map(run => <button type="button" key={run.id} aria-pressed={run.id === selected}
            onClick={() => { setSelected(run.id); setDivider(50) }}>
            {run.name} · {RUN_STATUS[run.status] ?? run.status}</button>)}
        </div>
        {shown && (
          <>
            <ul aria-label="测试的 LoRA">{(shown.loras ?? []).map((lora, index) =>
              <li key={index}>{loraLabel(lora, all)}</li>)}</ul>
            <p>种子 {shown.seed} · {shown.prompt}</p>
            {shown.error && <p role="alert">{shown.error}</p>}
            {shown.status === 'completed'
              ? <Compare base={`${ROOT}/runs/${shown.id}/preview/base`} lora={`${ROOT}/runs/${shown.id}/preview/lora`}
                divider={divider} setDivider={setDivider} />
              : <p>{RUN_STATUS[shown.status] ?? shown.status}</p>}
          </>
        )}
      </section>
    </div>
  )
}
