import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import { ACTIVE, ROOT, request, type RunDetail } from './api'
import { checkpointLabel, sampleName, samplesStatus, type SamplePair } from './samples'

/** One image; a 404 (not generated yet) shows a placeholder and is retried whenever `step` advances. */
function Cell({ url, step, label, onOpen }: { url: string; step: number; label: string; onOpen?: () => void }) {
  const [failedAt, setFailedAt] = useState<number | null>(null)
  if (failedAt === step) return <span className="training-samples-empty" aria-label={`${label}(未生成)`}>…</span>
  const image = <img src={url} alt={label} loading="lazy" onError={() => setFailedAt(step)} />
  return onOpen ? <button type="button" onClick={onOpen} title="在效果预览中对比">{image}</button> : image
}

type Props = {
  samplesRun: string
  viewing: boolean
  onOpen: (pair: SamplePair) => void
}

/** 自动样图: status, cancel, and the prompt x (base + checkpoint) grid of a training run's samples run. */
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
  const run = detail.data
  if (!run) return <section><h3>自动样图</h3><p>{detail.error ? detail.error.message : '加载中'}</p></section>
  const prompts = run.prompts ?? []
  const checkpoints = run.checkpoints ?? []
  const source = run.source_run
  return (
    <section className="training-samples-grid">
      <h3>自动样图</h3>
      <p>{samplesStatus(run)}</p>
      {ACTIVE.includes(run.status) && <button disabled={cancel.isPending || run.status === 'cancelling'}
        onClick={() => cancel.mutate()}>取消</button>}
      {cancel.error && <p role="alert">{cancel.error.message}</p>}
      <div className="training-samples-scroll">
        <table>
          <thead>
            <tr><th scope="col">提示词</th><th scope="col">底模</th>
              {checkpoints.map(name => <th scope="col" key={name}>{checkpointLabel(name)}</th>)}</tr>
          </thead>
          <tbody>
            {prompts.map((prompt, index) => (
              <tr key={index}>
                <th scope="row" title={prompt}>{prompt}</th>
                <td><Cell url={`${ROOT}/runs/${samplesRun}/samples/${sampleName(null, index)}`} step={run.step}
                  label={`底模 ${index + 1}`} /></td>
                {checkpoints.map(name => (
                  <td key={name}>
                    <Cell url={`${ROOT}/runs/${samplesRun}/samples/${sampleName(name, index)}`} step={run.step}
                      label={`${checkpointLabel(name)} ${index + 1}`}
                      onOpen={source ? () => onOpen({ samplesRun, source, checkpoint: name, index, prompt }) : undefined} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
