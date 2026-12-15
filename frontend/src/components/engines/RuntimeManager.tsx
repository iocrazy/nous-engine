import { useId, useState, type ReactNode } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'

interface RuntimeInfo {
  id: string
  name: string
  installed_version: string | null
  path: string
  source_path?: string
  locked?: boolean
  provisioning: 'release' | 'prepared' | 'deployment'
  provisioning_label?: string
  job: {
    status: 'installing' | 'installed' | 'failed'
    version: string
    detail: string | null
  } | null
}

export default function RuntimeManager({ activeRuntimeIds, comfyDetails }: {
  activeRuntimeIds: Set<string>
  comfyDetails: ReactNode
}) {
  const runtimes = useQuery({
    queryKey: ['runtimes'],
    queryFn: () => apiFetch<RuntimeInfo[]>('/api/v1/runtimes'),
    refetchInterval: query => query.state.data?.some(runtime => runtime.job?.status === 'installing') ? 1_000 : 5_000,
  })

  if (runtimes.isPending) return <p role="status">正在读取引擎…</p>
  if (runtimes.isError && !runtimes.data) return <p role="alert">{runtimes.error.message}</p>

  return (
    <>
      {runtimes.isError && <p role="alert">{runtimes.error.message}</p>}
      <div className="console-card console-table-wrap">
        <table className="console-table" aria-label="推理引擎">
          <thead>
            <tr>
              <th scope="col">引擎</th>
              <th scope="col">已安装版本</th>
              <th scope="col">操作</th>
            </tr>
          </thead>
          <tbody>
            {runtimes.data?.map(runtime => (
              <RuntimeRow
                key={runtime.id}
                runtime={runtime}
                active={activeRuntimeIds.has(runtime.id)}
                details={runtime.id === 'comfyui' ? comfyDetails : runtime.id === 'tts' ? <TtsDependencies /> : null}
              />
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

const actionClass = 'rounded border border-[var(--border)] px-3 py-1.5 text-xs disabled:opacity-50'

function RuntimeRow({ runtime, active, details }: {
  runtime: RuntimeInfo
  active: boolean
  details: ReactNode
}) {
  const [expanded, setExpanded] = useState(false)
  const detailsId = useId()
  const queryClient = useQueryClient()
  const latest = useMutation({
    mutationFn: () => apiFetch<{ version: string }>(`/api/v1/runtimes/${runtime.id}/latest`),
  })
  const install = useMutation({
    mutationFn: (version: string) => apiFetch(`/api/v1/runtimes/${runtime.id}/install`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ version }),
    }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['runtimes'] }),
  })
  const managed = runtime.provisioning !== 'deployment'
  const busy = runtime.job?.status === 'installing' || install.isPending
  const blocked = runtime.locked || active
  const available = latest.data?.version
  const update = available && available !== runtime.installed_version
  const error = install.error?.message || latest.error?.message
    || (runtime.job?.status === 'failed' ? runtime.job.detail : null)

  return (
    <>
      <tr>
        <th scope="row">
          <strong>{runtime.name}</strong>
          {active && <span className="metric-detail">使用中</span>}
        </th>
        <td>
          {runtime.installed_version ?? '未安装'}
          {runtime.provisioning_label && <span className="metric-detail">{runtime.provisioning_label}</span>}
        </td>
        <td>
          <div className="flex flex-wrap items-center gap-2">
            {managed && (
              <button className={actionClass} disabled={latest.isPending || busy} onClick={() => latest.mutate()}>
                {latest.isPending ? '查询中…' : '检查版本'}
              </button>
            )}
            {managed && update && (
              <button className={actionClass} disabled={busy || blocked} onClick={() => install.mutate(available)}>
                {runtime.provisioning === 'prepared' ? '启用' : runtime.installed_version ? '升级到' : '安装'} {available}
              </button>
            )}
            <button
              className={actionClass}
              aria-expanded={expanded}
              aria-controls={detailsId}
              aria-label={`${runtime.name} 详情`}
              onClick={() => setExpanded(value => !value)}
            >
              详情
            </button>
          </div>
          {busy && <p role="status">正在安装 {runtime.job?.version ?? available}…</p>}
          {managed && blocked && update && <p className="metric-detail">启用新版本前需停止该引擎</p>}
          {!update && available && <p className="metric-detail">版本已就绪</p>}
          {error && <p role="alert">{error}</p>}
        </td>
      </tr>
      <tr id={detailsId} hidden={!expanded}>
        <td colSpan={3}>
          {expanded && (
            <>
              <dl className="mb-3 grid gap-2 [overflow-wrap:anywhere]">
                <div><dt className="metric-detail">安装目录</dt><dd className="font-mono">{runtime.path}</dd></div>
                {runtime.source_path && (
                  <div><dt className="metric-detail">源码目录</dt><dd className="font-mono">{runtime.source_path}</dd></div>
                )}
              </dl>
              {details}
            </>
          )}
        </td>
      </tr>
    </>
  )
}

interface TtsDependency {
  engine: string
  probe_module: string
  installed: boolean
  pip_specs: string[]
  install_state?: { status: string; detail: string }
}

function TtsDependencies() {
  const queryClient = useQueryClient()
  const dependencies = useQuery({
    queryKey: ['tts-dependencies'],
    queryFn: () => apiFetch<Record<string, TtsDependency>>('/api/v1/engines/deps'),
    refetchInterval: 2_000,
  })
  const install = useMutation({
    mutationFn: (engine: string) => apiFetch(`/api/v1/engines/${encodeURIComponent(engine)}/install_deps`, { method: 'POST' }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['tts-dependencies'] }),
  })

  const entries = [...new Map(Object.values(dependencies.data ?? {}).map(dep => [dep.probe_module, dep])).values()]
  return (
    <div>
      <h3 className="font-semibold">语音依赖</h3>
      {dependencies.isPending && <p role="status">读取中…</p>}
      {(dependencies.error || install.error) && <p role="alert">{(dependencies.error || install.error)?.message}</p>}
      {entries.map(dep => (
        <div key={dep.probe_module} className="mt-2 flex flex-wrap items-center gap-3">
          <span>{dep.probe_module}</span>
          <span>{dep.installed ? '已安装' : '未安装'}</span>
          {dep.install_state?.status === 'installing' && <span role="status">安装中…</span>}
          {dep.install_state?.status === 'install_failed' && <span role="alert">{dep.install_state.detail}</span>}
          {!dep.installed && dep.pip_specs.length > 0 && dep.install_state?.status !== 'installing' && (
            <button className={actionClass} disabled={install.isPending} onClick={() => install.mutate(dep.engine)}>
              安装
            </button>
          )}
        </div>
      ))}
    </div>
  )
}
