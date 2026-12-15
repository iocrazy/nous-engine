import { useId, useState, type ReactNode } from 'react'
import { useMutation, useQueries, useQuery, useQueryClient, type UseQueryResult } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'

interface RuntimeInfo {
  id: string
  name: string
  installed_version: string | null
  path: string
  source_path?: string
  locked?: boolean
  provisioning: 'release' | 'prepared' | 'pinned' | 'deployment'
  pinned_version?: string | null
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
  const [expandedRuntime, setExpandedRuntime] = useState<string | null>(null)
  const runtimes = useQuery({
    queryKey: ['runtimes'],
    queryFn: () => apiFetch<RuntimeInfo[]>('/api/v1/runtimes'),
    refetchInterval: query => query.state.data?.some(runtime => runtime.job?.status === 'installing') ? 1_000 : 5_000,
  })

  const rows = runtimes.data ?? []
  const checks = useQueries({
    queries: rows.map(runtime => ({
      queryKey: ['runtime-version', runtime.id],
      queryFn: () => apiFetch<{ version: string }>(`/api/v1/runtimes/${runtime.id}/latest`),
      enabled: false,
      retry: false,
    })),
  })
  const checking = checks.some(check => check.isFetching)
  function checkVersions() {
    rows.forEach((runtime, index) => {
      if (runtime.job?.status === 'installing') return
      if (runtime.provisioning === 'release' || runtime.provisioning === 'prepared') {
        void checks[index].refetch()
      }
    })
  }

  if (runtimes.isPending) return <p role="status">正在读取引擎…</p>
  if (runtimes.isError && !runtimes.data) return <p role="alert">{runtimes.error.message}</p>

  return (
    <>
      <div className="mb-3 flex items-center justify-between gap-3">
        <h2 id="dashboard-engines-title" className="text-lg font-semibold">引擎</h2>
        <button className={actionClass} disabled={checking} onClick={checkVersions}>
          {checking ? '正在检查…' : '检查更新'}
        </button>
      </div>
      {runtimes.isError && <p role="alert">{runtimes.error.message}</p>}
      <div className="console-card console-table-wrap">
        <table className="console-table min-w-[680px] table-fixed" aria-label="推理引擎">
          <thead>
            <tr>
              <th scope="col" className="w-[20%]">引擎</th>
              <th scope="col" className="w-[14%]">已安装版本</th>
              <th scope="col" className="w-[16%]">可用版本</th>
              <th scope="col" className="w-[24%]">状态</th>
              <th scope="col" className="w-[26%] text-right">操作</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((runtime, index) => (
              <RuntimeRow
                key={runtime.id}
                runtime={runtime}
                latest={checks[index]}
                active={activeRuntimeIds.has(runtime.id)}
                expanded={expandedRuntime === runtime.id}
                toggleDetails={() => setExpandedRuntime(current => current === runtime.id ? null : runtime.id)}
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

const VERSION_SOURCE: Record<RuntimeInfo['provisioning'], string> = {
  release: '在线更新',
  prepared: '本机已部署版本',
  pinned: '固定版本',
  deployment: '后端环境',
}

function RuntimeRow({ runtime, latest, active, expanded, toggleDetails, details }: {
  runtime: RuntimeInfo
  latest: UseQueryResult<{ version: string }>
  active: boolean
  expanded: boolean
  toggleDetails: () => void
  details: ReactNode
}) {
  const detailsId = useId()
  const queryClient = useQueryClient()
  const install = useMutation({
    mutationFn: (version: string) => apiFetch(`/api/v1/runtimes/${runtime.id}/install`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ version }),
    }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['runtimes'] }),
  })
  const prepared = runtime.provisioning === 'prepared'
  const pinned = runtime.provisioning === 'pinned'
  const busy = runtime.job?.status === 'installing' || install.isPending
  const blocked = runtime.locked || active
  const installed = runtime.installed_version
  const available = pinned ? runtime.pinned_version : latest.isError ? undefined : latest.data?.version
  const update = available && available !== installed && (
    !installed || pinned || available.localeCompare(installed, undefined, { numeric: true }) > 0
  )
  const action = prepared ? '启用' : !installed || pinned ? '安装' : '升级'
  const error = install.error?.message || latest.error?.message
  const failed = runtime.job?.status === 'failed'

  let state = runtime.provisioning === 'deployment' ? '随服务部署' : '尚未检查'
  if (busy) state = `${action}中 ${runtime.job?.version ?? available ?? ''}`.trim()
  else if (failed) state = '操作失败，查看详情'
  else if (latest.isFetching) state = '正在检查…'
  else if (error) state = ''
  else if (update && active) state = '请先卸载关联模型'
  else if (update && blocked) state = '请先停止引擎'
  else if (update) state = `可${action}`
  else if (available === installed && installed) {
    state = prepared ? '本机暂无新版本' : pinned ? '已安装固定版本' : '已是最新发行版'
  } else if (available) state = '已安装版本较新'

  return (
    <>
      <tr className="[&>td]:align-middle">
        <th scope="row">
          <strong>{runtime.name}</strong>
          {blocked && !busy && <span className="ml-2 text-xs text-[var(--ok)]">使用中</span>}
          <span className="metric-detail">{VERSION_SOURCE[runtime.provisioning]}</span>
        </th>
        <td>{installed ?? '未安装'}</td>
        <td>{available ?? '—'}</td>
        <td className="[overflow-wrap:anywhere]">
          {state && <p role={busy ? 'status' : undefined} className={update && !blocked ? 'text-[var(--accent)]' : ''}>{state}</p>}
          {error && <p className="metric-detail" role="alert">{error}</p>}
        </td>
        <td>
          <div className="flex flex-wrap items-center justify-end gap-2">
            {latest.isError && (
              <button className={actionClass} disabled={latest.isFetching || busy} onClick={() => void latest.refetch()}>
                重试
              </button>
            )}
            {update && (
              <button
                className={actionClass}
                aria-label={`${action}${action === '升级' ? '到' : ''} ${available}`}
                disabled={busy || blocked || latest.isFetching}
                onClick={() => install.mutate(available)}
              >
                {action}
              </button>
            )}
            <button
              className={actionClass}
              aria-expanded={expanded}
              aria-controls={detailsId}
              aria-label={`${runtime.name} 详情`}
              onClick={toggleDetails}
            >
              {expanded ? '收起' : '详情'}
            </button>
          </div>
        </td>
      </tr>
      <tr id={detailsId} hidden={!expanded}>
        <td colSpan={5}>
          {expanded && (
            <>
              {runtime.provisioning_label && <p className="metric-detail mb-2">{runtime.provisioning_label}</p>}
              {failed && runtime.job?.detail && (
                <p role="alert" className="mb-2 [overflow-wrap:anywhere]">{runtime.job.detail}</p>
              )}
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
