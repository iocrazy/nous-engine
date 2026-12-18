import { useEffect, useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import EditLaunchGroups from './EditLaunchGroups'
import EnvironmentPanel from './EnvironmentPanel'
import AdvancedParams from './launch/AdvancedParams'
import SampleSettings from './launch/SampleSettings'
import { stepsSummary } from './launch/steps'
import { ROOT, request, useDatasetDetail, useEnvironment, useReportError, type Run, type RunDetail, type Tab } from './api'
import { groupRows } from './dataset/groups'
import {
  ADVANCED_DEFAULTS, CHECKPOINT_FILE, MIN_FREE_GIB, SAMPLE_DEFAULTS, launchBlocked, launchDisabledReason, paramsProblem,
  rejectedGroups, resolutionProblem, runBody, type AdvancedState, type LaunchParams, type SampleState,
} from './launch'

const DEFAULTS: LaunchParams = { epochs: 3, repeat: 1, rank: 32, learning_rate: 0.0001, max_pixels: 1048576, save_steps: 0 }
const SETTINGS: { key: keyof LaunchParams; label: string; min: number; max: number; step: number }[] = [
  { key: 'epochs', label: '训练轮数', min: 1, max: 100, step: 1 },
  { key: 'repeat', label: '数据重复次数', min: 1, max: 100, step: 1 },
  { key: 'rank', label: 'LoRA Rank', min: 1, max: 128, step: 1 },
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
  const [advanced, setAdvanced] = useState<AdvancedState>(ADVANCED_DEFAULTS)
  const [samples, setSamples] = useState<SampleState>(SAMPLE_DEFAULTS)
  const [resumeRunId, setResumeRunId] = useState('')
  const [resumeFile, setResumeFile] = useState('')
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

  // 从已有 LoRA 继续: finished trainings of the same mode; the source's Rank is the only one that fits.
  const runs = useQuery({
    queryKey: ['training', 'runs'], enabled: active,
    queryFn: ({ signal }) => apiFetch<Run[]>(ROOT + '/runs', { signal }),
  })
  const sources = (runs.data ?? []).filter(run => run.kind === 'training' && run.status === 'completed'
    && run.mode === (edit ? 'edit' : 'image') && run.rank !== null)
  const source = sources.find(run => run.id === resumeRunId)
  const sourceDetail = useQuery({
    queryKey: ['training', 'run', resumeRunId], enabled: active && Boolean(source),
    queryFn: ({ signal }) => apiFetch<RunDetail>(ROOT + '/runs/' + resumeRunId, { signal }),
  })
  const checkpoints = (sourceDetail.data?.artifacts ?? []).filter(name => CHECKPOINT_FILE.test(name))
  const checkpoint = checkpoints.includes(resumeFile) ? resumeFile : ''
  const effective = source?.rank != null ? { ...params, rank: source.rank } : params
  const resume = source ? { run: source.id, checkpoint } : null

  const submit = useMutation({
    mutationFn: () => request<Run>('/runs', 'POST', runBody(edit, effective, jobName, datasetId, picked, allowBlank,
      advanced, resume && checkpoint ? { ...resume, rank: effective.rank } : null, samples)),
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
    problem: paramsProblem(effective, advanced, resume, samples),
  })
  const freeGib = check.data?.gpu ? check.data.gpu.free_mib / 1024 : null

  return (
    <>
      <EnvironmentPanel check={check} />
      {/* noValidate: the browser's own check would silently block on a field folded inside 高级参数;
          `reason` names the field instead, and nothing is sent while it is set. */}
      <form className="training-panel" noValidate onSubmit={e => { e.preventDefault(); if (!reason) submit.mutate() }}>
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
        <div className="training-params">
          {SETTINGS.map(field => (
            <label key={field.key}>{field.label}<input type="number" required value={effective[field.key]}
              min={field.min} max={field.max} step={field.step}
              disabled={field.key === 'rank' && Boolean(source)} onChange={e =>
                setParams(previous => ({ ...previous, [field.key]: e.target.valueAsNumber }))} /></label>
          ))}
        </div>
        <label>触发词<input value={advanced.trigger} maxLength={100} placeholder="可不填"
          onChange={e => setAdvanced(previous => ({ ...previous, trigger: e.target.value }))} />
          <small>训练时加在每条描述前</small></label>
        <p>{stepsSummary({ count: picked.length, repeat: params.repeat, epochs: params.epochs,
          saveSteps: params.save_steps, accumulation: advanced.gradient_accumulation_steps })}</p>
        <AdvancedParams params={params} setParams={setParams} advanced={advanced} setAdvanced={setAdvanced}
          resolutionProblem={resolutionProblem(advanced, params.max_pixels)} />
        {freeGib !== null && (
          <p>训练卡空闲 {freeGib.toFixed(1)} GiB / 配方下限 {MIN_FREE_GIB} GiB
            {freeGib < MIN_FREE_GIB && <><br />可等待设备空闲；任务会排队等待</>}</p>
        )}
        <div className="training-params">
          <label>从已有 LoRA 继续<select value={source?.id ?? ''} onChange={e => { setResumeRunId(e.target.value); setResumeFile('') }}>
            <option value="">不继续（从头训练）</option>
            {sources.map(run => <option key={run.id} value={run.id}>{run.name} · Rank {run.rank}</option>)}
          </select></label>
          {source && (
            <label>Checkpoint<select value={checkpoint} onChange={e => setResumeFile(e.target.value)}>
              <option value="">选择 checkpoint</option>
              {checkpoints.map(name => <option key={name} value={name}>{name}</option>)}
            </select></label>
          )}
        </div>
        <SampleSettings value={samples} setValue={setSamples} groups={edit ? picked : null} />
        {check.data && <p>训练器 · {check.data.trainer === 'diffsynth' ? 'DiffSynth-Studio' : check.data.trainer}</p>}
        <label className="training-check"><input type="checkbox" checked={allowBlank} onChange={e => {
          setAllowBlank(e.target.checked)
          submit.reset()
        }} />
          {edit ? '允许空描述（目标图没有编辑指令的组也参与训练）' : '允许选中素材使用空描述'}</label>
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
