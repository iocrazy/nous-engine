import { useState, type ReactNode } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import { ACTIVE, RETRYABLE, ROOT, request, type LiveSamples, type RunDetail } from './api'
import {
  cellIndex, cellReady, checkpointLabel, liveCellIndex, liveCellState, liveCheckpoints, liveFrontier, sampleName,
  samplesStatus, type SamplePair,
} from './samples'

const placeholder = (label: string, state = '未生成') =>
  <span className="training-samples-empty" aria-label={`${label}(${state})`}>…</span>
const missing = (label: string) => <span className="training-samples-empty" aria-label={`${label}(未生成)`}>未生成</span>

/**
 * An image, as a button into the comparison when `onOpen` is given. `eager`: load even while scrolled out of view
 * (the live grid needs every load / error event to find gaps).
 */
function Picture({ url, label, onOpen, onLoad, onError, eager = false }: {
  url: string; label: string; onOpen?: () => void; onLoad?: () => void; onError: () => void; eager?: boolean
}) {
  const image = <img src={url} alt={label} loading={eager ? 'eager' : 'lazy'} onLoad={onLoad} onError={onError} />
  return onOpen ? <button type="button" onClick={onOpen} title="在效果预览中对比">{image}</button> : image
}

/**
 * One image of a samples run. `ready` false (not written yet, by `cellReady`) shows the placeholder without a request;
 * a 404 anyway also shows it and is retried whenever `step` advances.
 */
function Cell({ url, ready, step, label, onOpen }: {
  url: string; ready: boolean; step: number; label: string; onOpen?: () => void
}) {
  const [failedAt, setFailedAt] = useState<number | null>(null)
  if (!ready || failedAt === step) return placeholder(label)
  return <Picture url={url} label={label} onOpen={onOpen} onError={() => setFailedAt(step)} />
}

/** The prompt x (base + checkpoint) table; `cell` renders one image (`null` checkpoint = the base column). */
function SampleTable({ prompts, checkpoints, base = true, cell }: {
  prompts: string[]; checkpoints: string[]; base?: boolean
  cell: (checkpoint: string | null, column: number | null, index: number, prompt: string) => ReactNode
}) {
  return (
    <div className="training-samples-scroll">
      <table>
        <thead>
          <tr><th scope="col">提示词</th>{base && <th scope="col">底模</th>}
            {checkpoints.map(name => <th scope="col" key={name}>{checkpointLabel(name)}</th>)}</tr>
        </thead>
        <tbody>
          {prompts.map((prompt, index) => (
            <tr key={index}>
              <th scope="row" title={prompt}>{prompt}</th>
              {base && <td>{cell(null, null, index, prompt)}</td>}
              {checkpoints.map((name, column) => <td key={name}>{cell(name, column, index, prompt)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

type Props = {
  samplesRun: string
  viewing: boolean
  onOpen: (pair: SamplePair) => void
}

/** 自动样图: status, cancel or 重新生成, and the prompt x (base + checkpoint) grid of a training run's samples run. */
export default function SamplesGrid({ samplesRun, viewing, onOpen }: Props) {
  const client = useQueryClient()
  const detail = useQuery({
    queryKey: ['training', 'run', samplesRun], enabled: viewing,
    queryFn: ({ signal }) => apiFetch<RunDetail>(ROOT + '/runs/' + samplesRun, { signal }),
    refetchInterval: viewing ? (query) => ACTIVE.includes(query.state.data?.status ?? 'queued') ? 2000 : false : false,
  })
  const cancel = useMutation({
    mutationFn: () => request<unknown>(`/runs/${samplesRun}/cancel`, 'POST'),
    onSuccess: () => client.invalidateQueries({ queryKey: ['training', 'run', samplesRun] }),
  })
  // The new samples run becomes the training run's `samples_run` (list and detail): refetch both so the grid
  // switches to it.
  const retry = useMutation({
    mutationFn: () => request<unknown>(`/runs/${samplesRun}/retry`, 'POST'),
    onSuccess: () => Promise.all([
      client.invalidateQueries({ queryKey: ['training', 'runs'] }),
      client.invalidateQueries({ queryKey: ['training', 'run'] }),
    ]),
  })
  const run = detail.data
  if (!run) return <section><h3>自动样图</h3><p>{detail.error ? detail.error.message : '加载中'}</p></section>
  const prompts = run.prompts ?? []
  const source = run.source_run
  return (
    <section className="training-samples-grid">
      <h3>自动样图</h3>
      <p>{samplesStatus(run)}</p>
      {ACTIVE.includes(run.status) && <button disabled={cancel.isPending || run.status === 'cancelling'}
        onClick={() => cancel.mutate()}>取消</button>}
      {RETRYABLE.includes(run.status) && <button disabled={retry.isPending}
        onClick={() => retry.mutate()}>重新生成</button>}
      {(cancel.error || retry.error) && <p role="alert">{(cancel.error || retry.error)?.message}</p>}
      <SampleTable prompts={prompts} checkpoints={run.checkpoints ?? []} cell={(name, column, index, prompt) => {
        const label = name === null ? `底模 ${index + 1}` : `${checkpointLabel(name)} ${index + 1}`
        return <Cell url={`${ROOT}/runs/${samplesRun}/samples/${sampleName(name, index)}`} step={run.step}
          ready={cellReady(run, cellIndex(column, index, prompts.length))} label={label}
          onOpen={name !== null && source ? () => onOpen({ samplesRun, source, checkpoint: name, index, prompt }) : undefined} />
      }} />
    </section>
  )
}

/**
 * 训练中样图: the grid a training run renders itself after each checkpoint it saves (`live_samples`), images served by
 * the training run. Mount it keyed on the run: what loaded and what failed is remembered per run.
 */
export function LiveSamplesGrid({ run, live, onOpen }: {
  run: RunDetail; live: LiveSamples; onOpen: (pair: SamplePair) => void
}) {
  const [maxLoaded, setMaxLoaded] = useState(-1)
  // Cell index -> the `done` count at which its image failed to load.
  const [failed, setFailed] = useState<ReadonlyMap<number, number>>(new Map())
  const { prompts, stems, done } = live
  const base = stems.includes('base')
  const checkpoints = liveCheckpoints(stems)
  const finished = !ACTIVE.includes(run.status)
  const frontier = liveFrontier(done, [...failed.keys()])
  const total = stems.length * prompts.length
  return (
    <section className="training-samples-grid">
      <h3>训练中样图</h3>
      <p>已生成 {done} / {total} 张{finished && done < total ? `,${total - done} 张未生成` : ''}</p>
      {!base && <p>续训任务没有底模样图,不能对比</p>}
      <SampleTable prompts={prompts} checkpoints={checkpoints} base={base} cell={(name, _column, index, prompt) => {
        const label = name === null ? `底模 ${index + 1}` : `${checkpointLabel(name)} ${index + 1}`
        const cell = liveCellIndex(stems, name, index, prompts.length)
        const state = liveCellState(cell, { done, finished, frontier, maxLoaded, failedAt: failed.get(cell) })
        if (state === 'missing') return missing(label)
        if (state === 'pending') return placeholder(label, '等待生成')
        return <Picture url={`${ROOT}/runs/${run.id}/samples/${sampleName(name, index)}`} label={label} eager
          onOpen={name !== null && base
            ? () => onOpen({ samplesRun: run.id, source: run.id, checkpoint: name, index, prompt }) : undefined}
          onLoad={() => {
            setMaxLoaded(previous => Math.max(previous, cell))
            setFailed(previous => {
              if (!previous.has(cell)) return previous
              const next = new Map(previous)
              next.delete(cell)
              return next
            })
          }}
          onError={() => setFailed(previous => new Map(previous).set(cell, done))} />
      }} />
    </section>
  )
}
