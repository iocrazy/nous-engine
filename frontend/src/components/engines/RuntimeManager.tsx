import { useState } from 'react'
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

export default function RuntimeManager({ activeRuntimeIds }: { activeRuntimeIds: Set<string> }) {
  const runtimes = useQuery({
    queryKey: ['runtimes'],
    queryFn: () => apiFetch<RuntimeInfo[]>('/api/v1/runtimes'),
    refetchInterval: query => query.state.data?.some(runtime => runtime.job?.status === 'installing') ? 1_000 : 5_000,
  })

  return (
    <div className="flex flex-col gap-2 py-3" aria-label="推理运行时" style={{ borderTop: '1px solid var(--border)' }}>
      {runtimes.isPending && <span>读取已安装运行时…</span>}
      {runtimes.isError && <span role="alert">{runtimes.error.message}</span>}
      {runtimes.data?.map(runtime => runtime.provisioning !== 'deployment' ? (
        <RuntimeRow key={runtime.id} runtime={runtime} active={!!runtime.locked || activeRuntimeIds.has(runtime.id)} />
      ) : (
        <div key={runtime.id} className="flex flex-wrap items-center gap-3 text-sm">
          <RuntimeIdentity runtime={runtime} />
          <span className="text-[var(--muted)]">{runtime.provisioning_label}</span>
          {runtime.id === 'tts' && <TtsDependencies />}
        </div>
      ))}
    </div>
  )
}

function RuntimeIdentity({ runtime }: { runtime: RuntimeInfo }) {
  return (
    <>
      <strong>{runtime.name}</strong>
      <span>{runtime.installed_version ? `已安装 ${runtime.installed_version}` : '未安装'}</span>
      <span className="break-all font-mono text-xs text-[var(--muted)]" title={runtime.source_path}>{runtime.path}</span>
    </>
  )
}

function RuntimeRow({ runtime, active }: { runtime: RuntimeInfo; active: boolean }) {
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
  const busy = runtime.job?.status === 'installing' || install.isPending
  const available = latest.data?.version
  const update = available && available !== runtime.installed_version
  const error = install.error?.message || latest.error?.message
    || (runtime.job?.status === 'failed' ? runtime.job.detail : null)

  return (
    <div className="flex flex-wrap items-center gap-3 text-sm">
      <RuntimeIdentity runtime={runtime} />
      {runtime.provisioning_label && <span className="text-[var(--muted)]">{runtime.provisioning_label}</span>}
      <button className="rounded border border-[var(--border)] px-3 py-1.5 text-xs disabled:opacity-50" disabled={latest.isPending || busy} onClick={() => latest.mutate()}>
        {latest.isPending ? '查询中…' : '检查版本'}
      </button>
      {update && (
        <button className="rounded border border-[var(--border)] px-3 py-1.5 text-xs disabled:opacity-50" disabled={busy || active} onClick={() => install.mutate(available)}>
          {runtime.provisioning === 'prepared' ? '启用' : runtime.installed_version ? '升级到' : '安装'} {available}
        </button>
      )}
      {busy && <span role="status">正在安装 {runtime.job?.version ?? available}…</span>}
      {active && update && <span>启用新版本前需停止该运行时</span>}
      {!update && available && <span>版本已就绪</span>}
      {error && <span role="alert">{error}</span>}
    </div>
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
  const [expanded, setExpanded] = useState(false)
  const queryClient = useQueryClient()
  const dependencies = useQuery({
    queryKey: ['tts-dependencies'],
    queryFn: () => apiFetch<Record<string, TtsDependency>>('/api/v1/engines/deps'),
    enabled: expanded,
    refetchInterval: expanded ? 2_000 : false,
  })
  const install = useMutation({
    mutationFn: (engine: string) => apiFetch(`/api/v1/engines/${encodeURIComponent(engine)}/install_deps`, { method: 'POST' }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['tts-dependencies'] }),
  })

  const entries = [...new Map(Object.values(dependencies.data ?? {}).map(dep => [dep.probe_module, dep])).values()]
  return (
    <div className="basis-full">
      <button className="rounded border border-[var(--border)] px-3 py-1.5 text-xs" aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>
        语音依赖
      </button>
      {expanded && dependencies.isPending && <span> 读取中…</span>}
      {expanded && (dependencies.error || install.error) && <span role="alert"> {(dependencies.error || install.error)?.message}</span>}
      {expanded && entries.map(dep => (
        <div key={dep.probe_module} className="ml-3 mt-2 flex flex-wrap items-center gap-3">
          <span>{dep.probe_module}</span>
          <span>{dep.installed ? '已安装' : '未安装'}</span>
          {dep.install_state?.status === 'installing' && <span role="status">安装中…</span>}
          {dep.install_state?.status === 'install_failed' && <span role="alert">{dep.install_state.detail}</span>}
          {!dep.installed && dep.pip_specs.length > 0 && dep.install_state?.status !== 'installing' && (
            <button className="rounded border border-[var(--border)] px-3 py-1.5 text-xs disabled:opacity-50" disabled={install.isPending} onClick={() => install.mutate(dep.engine)}>
              安装
            </button>
          )}
        </div>
      ))}
    </div>
  )
}
