import { useEffect, useMemo, useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import EditLaunchGroups from './EditLaunchGroups'
import EnvironmentPanel from './EnvironmentPanel'
import { ROOT, request, useDatasetDetail, useEnvironment, useReportError, type Run, type Tab } from './api'
import { groupRows } from './dataset/groups'
import { launchBlocked, launchDisabledReason, rejectedGroups, runBody } from './launch'

const DEFAULTS = { epochs: 3, repeat: 1, rank: 32, learning_rate: 0.0001, max_pixels: 1048576, save_steps: 0 }
const SETTINGS: { key: keyof typeof DEFAULTS; label: string; min: number; max: number; step: number }[] = [
  { key: 'epochs', label: '训练轮数', min: 1, max: 100, step: 1 },
  { key: 'repeat', label: '数据重复次数', min: 1, max: 100, step: 1 },
  { key: 'rank', label: 'LoRA Rank', min: 1, max: 128, step: 1 },
  { key: 'learning_rate', label: '学习率', min: 0.00000001, max: 0.01, step: 0.00000001 },
  { key: 'max_pixels', label: '最大像素数', min: 65536, max: 4194304, step: 1 },
  { key: 'save_steps', label: '每几步保存（0 为每轮）', min: 0, max: 10000, step: 1 },
]

type Props = {
  active: boolean
  envActive: boolean
  datasetId: string
  /** Sample ids (plain dataset) or group keys (edit dataset), in display order. */
  picked: string[]
  setTab: (tab: Tab) => void
  setJobId: (id: string) => void
  onError: (error: Error | null) => void
}

export default function LaunchTab({ active, envActive, datasetId, picked, setTab, setJobId, onError }: Props) {
  const client = useQueryClient()
  const [jobName, setJobName] = useState('')
  const [params, setParams] = useState(DEFAULTS)
  const [allowBlank, setAllowBlank] = useState(false)
  const check = useEnvironment(envActive)
  const dataset = useDatasetDetail(datasetId)
  const edit = dataset.data?.mode === 'edit'
  const slots = useMemo(() => dataset.data?.slots ?? [], [dataset.data?.slots])

  // One training sample per group, so counts and the steps estimate below are in groups for edit datasets.
  const rows = useMemo(() => {
    if (!edit || !dataset.data) return []
    const byKey = new Map(groupRows(dataset.data.groups ?? [], dataset.data.samples, slots.length)
      .map(row => [row.key, row]))
    return picked.flatMap(key => byKey.get(key) ?? [])
  }, [edit, dataset.data, slots.length, picked])
  const blocked = edit ? launchBlocked(rows, picked, allowBlank) : []

  const submit = useMutation({
    mutationFn: () => request<Run>('/runs', 'POST', runBody(edit, params, jobName, datasetId, picked, allowBlank)),
    onSuccess: async (result) => {
      setJobId(result.id)
      setTab('训练记录')
      await client.invalidateQueries({ queryKey: ['training', 'runs'] })
    },
  })
  useReportError(onError, dataset.error || check.error || submit.error)
  // The 422 group list answers the inputs of that submit; drop it once the dataset or the selection changes.
  // Keyed on the values (not the array identity), so a re-render with the same selection does not reset.
  const inputsKey = `${datasetId}\n${picked.join('\n')}`
  const resetSubmit = submit.reset
  useEffect(() => { resetSubmit() }, [inputsKey, resetSubmit])

  const samplesById = new Map((dataset.data?.samples ?? []).map(sample => [sample.id, sample]))
  const rejected = rejectedGroups(submit.error)
  const reason = launchDisabledReason({
    canQueue: Boolean(check.data?.can_queue), loading: Boolean(datasetId) && !dataset.data,
    count: picked.length, name: jobName, edit, blocked,
  })

  return (
    <>
      <EnvironmentPanel check={check} />
      <form className="training-panel" onSubmit={e => { e.preventDefault(); submit.mutate() }}>
        <h2>Qwen-Image-2.1 · {edit ? '编辑 LoRA' : '文生图 LoRA'}</h2>
        <p>{dataset.data?.name ?? '尚未选择数据集'} · {picked.length} {edit ? '组' : '张'}已选</p>
        {active && picked.length > 0 && (edit
          ? <EditLaunchGroups datasetId={datasetId} slots={slots} rows={rows} blocked={blocked} />
          : (
            <div className="training-selected" aria-label="已选训练素材">
              {picked.map(id => <img key={id} loading="lazy"
                src={`${ROOT}/datasets/${datasetId}/samples/${id}`} alt={samplesById.get(id)?.name ?? '训练素材'} />)}
            </div>
          ))}
        <label>任务名称<input value={jobName} maxLength={120} required onChange={e => setJobName(e.target.value)} /></label>
        <details>
          <summary>高级参数</summary>
          <div className="training-params">
            {SETTINGS.map(field => (
              <label key={field.key}>{field.label}<input type="number" required value={params[field.key]}
                min={field.min} max={field.max} step={field.step} onChange={e =>
                  setParams(previous => ({ ...previous, [field.key]: e.target.valueAsNumber }))} /></label>
            ))}
          </div>
        </details>
        <label className="training-check"><input type="checkbox" checked={allowBlank} onChange={e => {
          setAllowBlank(e.target.checked)
          submit.reset()
        }} />
          {edit ? '允许空描述（目标图没有编辑指令的组也参与训练）' : '允许选中素材使用空描述'}</label>
        <p>预计 {picked.length * params.epochs * params.repeat} 步</p>
        {rejected.length > 0 && (
          <ul aria-label="不能训练的样本组" className="training-error">
            {rejected.map(item => <li key={item.key}>组 {item.key}：{item.problems.join('、')}</li>)}
          </ul>
        )}
        <div className="training-toolbar">
          <button className="training-primary" disabled={Boolean(reason) || submit.isPending}>开始训练</button>
          {reason && <small>{reason}</small>}
        </div>
      </form>
    </>
  )
}
