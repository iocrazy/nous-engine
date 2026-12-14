import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'

interface RuntimeInfo {
  id: string
  name: string
  installed_version: string | null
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
      {runtimes.data?.map(runtime => (
        <RuntimeRow key={runtime.id} runtime={runtime} active={activeRuntimeIds.has(runtime.id)} />
      ))}
    </div>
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
      <strong>{runtime.name}</strong>
      <span>{runtime.installed_version ? `已安装 ${runtime.installed_version}` : '未安装'}</span>
      <button className="rounded border border-[var(--border)] px-3 py-1.5 text-xs disabled:opacity-50" disabled={latest.isPending || busy} onClick={() => latest.mutate()}>
        {latest.isPending ? '查询中…' : '检查版本'}
      </button>
      {update && (
        <button className="rounded border border-[var(--border)] px-3 py-1.5 text-xs disabled:opacity-50" disabled={busy || active} onClick={() => install.mutate(available)}>
          {runtime.installed_version ? '升级到' : '安装'} {available}
        </button>
      )}
      {busy && <span role="status">正在安装 {runtime.job?.version ?? available}…</span>}
      {active && update && <span>升级前请卸载该运行时的模型</span>}
      {!update && available && <span>已是最新版本</span>}
      {error && <span role="alert">{error}</span>}
    </div>
  )
}
