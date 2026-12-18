import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { confirmDialog } from '../../stores/confirm'
import EditPreviewInputs from './EditPreviewInputs'
import JobShell from './JobShell'
import { ROOT, request, type Run } from './api'
import {
  emptyInput, previewBlockReason, previewBody, syncInput, uploadCountError, withGroup, withUpload, withUploadError,
} from './previewInput'
import { sourceMode } from './runMode'
import { checkpointLabel, sampleName, type SamplePair } from './samples'

type Props = {
  active: boolean
  viewing: boolean
  jobId: string
  setJobId: (id: string) => void
  setStatus: (status: string) => void
  divider: number
  pair: SamplePair | null
  setDivider: (value: number) => void
  onPick: () => void
  onError: (error: Error | null) => void
}

export default function PreviewTab({ active, viewing, jobId, setJobId, setStatus, divider, setDivider, pair, onPick, onError }: Props) {
  const client = useQueryClient()
  const [checkpoint, setCheckpoint] = useState('')
  const [previewPrompt, setPreviewPrompt] = useState('')
  const [seed, setSeed] = useState(42)
  const [filename, setFilename] = useState('')
  // Opening a sample-grid cell preselects its checkpoint; adjusted during render so it applies once per pair.
  const [seenPair, setSeenPair] = useState(pair)
  if (pair !== seenPair) {
    setSeenPair(pair)
    if (pair) setCheckpoint(pair.checkpoint)
  }
  const [rawInput, setInput] = useState(() => emptyInput(jobId))
  // Selecting another run drops the chosen group / uploaded token (also one that arrives late for the old run).
  const input = syncInput(rawInput, jobId)
  if (input !== rawInput) setInput(input)

  const createPreview = useMutation({
    mutationFn: ({ selected, edit }: { selected: string; edit: boolean }) => request<Run>(`/runs/${jobId}/preview`, 'POST',
      previewBody({ checkpoint: selected, prompt: previewPrompt, seed }, edit, input)),
    onSuccess: async (result) => {
      setJobId(result.id)
      await client.invalidateQueries({ queryKey: ['training', 'runs'] })
    },
  })

  const upload = useMutation({
    mutationFn: async ({ runId, files }: { runId: string; files: File[] }) => {
      const problem = uploadCountError(files.length)
      if (problem) throw new Error(problem)
      const form = new FormData()
      for (const file of files) form.append('files', file)
      return request<{ token: string }>(`/runs/${runId}/preview-inputs`, 'POST', form)
    },
    onSuccess: (result, { runId, files }) => setInput(withUpload(runId, result.token, files.map(file => file.name))),
    onError: (err, { runId }) => setInput(withUploadError(runId, err.message)),
  })

  const publish = useMutation({
    mutationFn: () => request<{ path: string; comfy_listed: boolean }>(`/runs/${jobId}/publish`, 'POST', { filename }),
    onSuccess: async (result) => {
      setStatus(result.comfy_listed
        ? `已发布到 ${result.path}，ComfyUI 已列出该 LoRA。`
        : `已写入 ${result.path}，可在 Playground 同步 LoRA 目录。`)
      await Promise.all([
        client.invalidateQueries({ queryKey: ['training', 'run', jobId] }),
        client.invalidateQueries({ queryKey: ['comfy', 'loras'] }),
      ])
    },
  })

  return (
    <JobShell active={active} viewing={viewing} jobId={jobId} setJobId={setJobId} setStatus={setStatus} onError={onError}
      error={createPreview.error || publish.error} onSelect={onPick}>
      {(run, runs) => {
        const selectedCheckpoint = run.artifacts.includes(checkpoint) ? checkpoint : run.artifacts[0]
        const edit = run.kind === 'training' && run.mode === 'edit'
        const uploading = upload.isPending && upload.variables?.runId === run.id
        const blockReason = previewBlockReason({ edit, input, prompt: previewPrompt, uploading })
        return (
          <>
            {run.kind === 'preview' ? (
              <>
                {run.checkpoint && <p>{run.checkpoint} · 种子 {run.seed}</p>}
                <p>{run.prompt}</p>
                {run.status === 'completed' && (
                  <>
                    <div className="training-compare">
                      <img src={`${ROOT}/runs/${run.id}/preview/base`} alt="底模样图" />
                      <img src={`${ROOT}/runs/${run.id}/preview/lora`} alt="LoRA 样图"
                        style={{ clipPath: `inset(0 0 0 ${divider}%)` }} />
                      <span aria-hidden style={{ left: `${divider}%` }} />
                    </div>
                    <label>底模 / LoRA 对比<input type="range" min={0} max={100} value={divider}
                      onChange={e => setDivider(e.target.valueAsNumber)} /></label>
                    {run.published && <p>已发布到 {run.published}</p>}
                    <form className="training-toolbar" onSubmit={async e => {
                      e.preventDefault()
                      if (await confirmDialog({
                        message: `发布 LoRA 到 qwen2.1/${filename}.safetensors？`, confirmText: '发布 LoRA',
                      })) publish.mutate()
                    }}>
                      <label>发布文件名<input maxLength={100} required value={filename}
                        placeholder={sourceMode(run, runs) === 'edit' ? '建议以 -edit 结尾，如 my-style-edit' : undefined}
                        onChange={e => setFilename(e.target.value)} /></label>
                      <button disabled={!filename.trim() || publish.isPending}>发布 LoRA</button>
                    </form>
                  </>
                )}
              </>
            ) : (
              <>
                {pair && pair.source === run.id && (
                  <>
                    <p>{checkpointLabel(pair.checkpoint)} · 提示词 {pair.index + 1}:{pair.prompt}</p>
                    <div className="training-compare">
                      <img src={`${ROOT}/runs/${pair.samplesRun}/samples/${sampleName(null, pair.index)}`} alt="底模样图" />
                      <img src={`${ROOT}/runs/${pair.samplesRun}/samples/${sampleName(pair.checkpoint, pair.index)}`}
                        alt="LoRA 样图" style={{ clipPath: `inset(0 0 0 ${divider}%)` }} />
                      <span aria-hidden style={{ left: `${divider}%` }} />
                    </div>
                    <label>底模 / LoRA 对比<input type="range" min={0} max={100} value={divider}
                      onChange={e => setDivider(e.target.valueAsNumber)} /></label>
                  </>
                )}
                <h3>Checkpoint</h3>
                <ul>{run.artifacts.map(name => <li key={name}><a href={`${ROOT}/runs/${run.id}/artifacts/${name}`}>{name}</a></li>)}</ul>
                {!run.artifacts.length && <p>暂无产物</p>}
                {run.loss.length > 0 && (
                  <div className="training-loss" aria-label="训练 Loss 曲线">
                    <ResponsiveContainer height={190} width="100%">
                      <LineChart data={run.loss}>
                        <CartesianGrid stroke="var(--border)" />
                        <XAxis dataKey="step" />
                        <YAxis domain={['auto', 'auto']} width={52} />
                        <Tooltip contentStyle={{ color: 'var(--text)', background: 'var(--card)', borderColor: 'var(--border)' }} />
                        <Line dataKey="loss" name="Loss" stroke="var(--accent)" dot={false} isAnimationActive={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}
                {run.status === 'completed' && selectedCheckpoint && (
                  <form className="training-panel" onSubmit={e => {
                    e.preventDefault()
                    createPreview.mutate({ selected: selectedCheckpoint, edit })
                  }}>
                    <label>选择 checkpoint<select value={selectedCheckpoint} onChange={e => setCheckpoint(e.target.value)}>
                      {run.artifacts.map(name => <option key={name}>{name}</option>)}
                    </select></label>
                    {edit && <EditPreviewInputs groups={run.groups} input={input} uploading={uploading}
                      onGroup={key => setInput(key ? withGroup(run.id, key) : emptyInput(run.id))}
                      onUpload={files => upload.mutate({ runId: run.id, files })} />}
                    <label>对比提示词<textarea required maxLength={2000} value={previewPrompt}
                      onChange={e => setPreviewPrompt(e.target.value)} /></label>
                    <label>固定种子<input required type="number" min={0} max={4294967295} value={seed}
                      onChange={e => setSeed(e.target.valueAsNumber)} /></label>
                    <div className="training-toolbar">
                      <button disabled={Boolean(blockReason) || createPreview.isPending}>生成底模与 LoRA 对比</button>
                      {blockReason && <small>{blockReason}</small>}
                    </div>
                  </form>
                )}
              </>
            )}
          </>
        )
      }}
    </JobShell>
  )
}
