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

  const env = check.data
  const total = env?.gpu ? env.gpu.total_mib / 1024 : null
  const captioned = edit ? null : picked.filter(id => samplesById.get(id)?.caption).length
  const envLine = !env ? (check.isFetching ? '正在检查训练环境…' : '训练环境未检查')
    : env.can_queue ? `已就绪 · ${env.trainer === 'diffsynth' ? 'DiffSynth-Studio' : env.trainer}`
      : env.trainer_error ?? env.gpu_error ?? env.storage_error ?? (env.missing.length ? `缺少组件:${env.missing.join('、')}` : '训练环境未就绪')

  return (
    <div className="training-launch">
      {/* noValidate: the browser's own check would silently block on a field folded inside 高级参数;
          `reason` names the field instead, and nothing is sent while it is set. */}
      <form className="training-launch-form" noValidate onSubmit={e => { e.preventDefault(); if (!reason) submit.mutate() }}>
        <section className="training-launch-card" aria-label="模型">
          <div className="training-card-title">
            <strong>模型</strong>
            <span className="training-badge">{edit ? '图像编辑' : '文生图'}</span>
          </div>
          <div className="training-model" data-ready={env?.can_queue || undefined}>
            <span aria-hidden />
            <div>
              <strong>Qwen-Image-2.1 · {edit ? '编辑 LoRA' : '文生图 LoRA'}</strong>
              <small>{envLine}</small>
            </div>
            <button type="button" onClick={() => void check.refetch()} disabled={check.isFetching}>
              {check.isFetching ? '检查中…' : '重新检查'}</button>
          </div>
          <details>
            <summary>环境详情</summary>
            <EnvironmentPanel check={check} bare />
          </details>
        </section>

        <section className="training-launch-card" aria-label="训练设置">
          <div className="training-card-title"><strong>训练设置</strong></div>
          <label>任务名称<input value={jobName} maxLength={120} required placeholder="例如:摄影风格 · LoRA"
            onChange={e => setJobName(e.target.value)} /></label>
          <div className="training-params">
            {SETTINGS.map(field => (
              <label key={field.key}>{field.label}<input type="number" required value={effective[field.key]}
                min={field.min} max={field.max} step={field.step}
                disabled={field.key === 'rank' && Boolean(source)} onChange={e =>
                  setParams(previous => ({ ...previous, [field.key]: e.target.valueAsNumber }))} /></label>
            ))}
          </div>
          <label>触发词<input value={advanced.trigger} maxLength={100} placeholder="可不填 · 训练时加在每条描述前"
            onChange={e => setAdvanced(previous => ({ ...previous, trigger: e.target.value }))} /></label>
          <p className="training-estimate">{stepsSummary({ count: picked.length, repeat: params.repeat, epochs: params.epochs,
            saveSteps: params.save_steps, accumulation: advanced.gradient_accumulation_steps })}</p>
        </section>

        <section className="training-launch-card" aria-label="显存">
          <div className="training-card-title">
            <strong>显存</strong>
            {freeGib !== null && <span className={freeGib < MIN_FREE_GIB ? 'training-warn' : 'training-ok'}>
              {freeGib < MIN_FREE_GIB ? '空闲不足,会排队' : '可以开始'}</span>}
          </div>
          {freeGib !== null && total !== null ? (
            <>
              <div className="training-vram" role="img"
                aria-label={`训练卡空闲 ${freeGib.toFixed(1)} GiB,共 ${total.toFixed(1)} GiB,训练需要空闲 ${MIN_FREE_GIB} GiB`}>
                <span style={{ width: `${Math.min(100, (1 - freeGib / total) * 100)}%` }} />
                <i style={{ left: `${Math.max(0, (1 - MIN_FREE_GIB / total) * 100)}%` }} />
              </div>
              <div className="training-inspector-row">
                <small>训练卡空闲 {freeGib.toFixed(1)} / {total.toFixed(1)} GiB</small>
                <small>训练需要空闲 ≥ {MIN_FREE_GIB} GiB</small>
              </div>
              <small className="training-hint">{env?.gpu?.name} · 与 ComfyUI 共用,ComfyUI 渲染时任务会排队等待</small>
            </>
          ) : <small className="training-hint">{env?.gpu_error ?? '还没有读到训练卡的显存'}</small>}
        </section>

        <SampleSettings value={samples} setValue={setSamples} groups={edit ? picked : null} />

        <section className="training-launch-card" aria-label="高级参数">
          <AdvancedParams params={params} setParams={setParams} advanced={advanced} setAdvanced={setAdvanced}
            resolutionProblem={resolutionProblem(advanced, params.max_pixels)} />
          <div className="training-params">
            <label>从已有 LoRA 继续<select value={source?.id ?? ''} onChange={e => { setResumeRunId(e.target.value); setResumeFile('') }}>
              <option value="">不继续(从头训练)</option>
              {sources.map(run => <option key={run.id} value={run.id}>{run.name} · Rank {run.rank}</option>)}
            </select></label>
            {source && (
              <label>Checkpoint<select value={checkpoint} onChange={e => setResumeFile(e.target.value)}>
                <option value="">选择 checkpoint</option>
                {checkpoints.map(name => <option key={name} value={name}>{name}</option>)}
              </select></label>
            )}
          </div>
          <label className="training-check"><input type="checkbox" checked={allowBlank} onChange={e => {
            setAllowBlank(e.target.checked)
            submit.reset()
          }} />
            {edit ? '允许空描述(目标图没有编辑指令的组也参与训练)' : '允许选中素材使用空描述'}</label>
        </section>

        {rejected.length > 0 && (
          <ul aria-label="不能训练的样本组" className="training-error">
            {rejected.map(item => <li key={item.key}>组 {item.key}:{item.problems.join('、')}</li>)}
          </ul>
        )}
        <div className="training-launch-bar">
          <small>{reason || `${picked.length} ${edit ? '组' : '张'} · ${dataset.data?.name ?? ''}`}</small>
          <button className="training-primary" disabled={Boolean(reason) || submit.isPending}>
            {submit.isPending ? '提交中…' : '开始训练'}</button>
        </div>
      </form>

      <section className="training-launch-material" aria-label="训练素材">
        <div className="training-card-title">
          <div className="training-page-head">
            <h2>{dataset.data?.name ?? '尚未选择数据集'}</h2>
            <small>已选 {picked.length} {edit ? '组' : '张'}{captioned !== null && picked.length > 0 ? ` · ${captioned} 张有描述` : ''}</small>
          </div>
          <button type="button" onClick={() => setTab('数据集')}>{picked.length ? '调整所选' : '去选择素材'}</button>
        </div>
        {!picked.length ? (
          <div className="training-empty">
            <strong>还没有选训练素材</strong>
            <span>在「数据集」里勾选素材或组,再点「用这些素材训练 →」。</span>
          </div>
        ) : active && (edit
          ? <EditLaunchGroups datasetId={datasetId} slots={slots} rows={rows} blocked={blocked} />
          : (
            <div className="training-tiles" aria-label="已选训练素材">
              {picked.map(id => {
                const sample = samplesById.get(id)
                return (
                  <figure key={id}>
                    <img loading="lazy" src={`${ROOT}/datasets/${datasetId}/samples/${id}`} alt={sample?.name ?? '训练素材'} />
                    <figcaption>{sample?.name}{sample && !sample.caption && <em> · 无描述</em>}</figcaption>
                  </figure>
                )
              })}
            </div>
          ))}
      </section>
    </div>
  )
}
