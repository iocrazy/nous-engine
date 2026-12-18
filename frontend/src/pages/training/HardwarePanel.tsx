import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import { ACTIVE, ROOT, useRuns, type Hardware } from './api'

const DASH = '—'
const show = (value: number | null | undefined, unit: string, digits = 0) =>
  value == null ? DASH : `${value.toFixed(digits)}${unit}`
const gib = (mib: number) => (mib / 1024).toFixed(1)

function Bar({ label, used, total }: { label: string; used: number | null | undefined; total: number | null | undefined }) {
  const known = used != null && total != null && total > 0
  return (
    <div className="training-hardware-bar">
      <span>{label}</span>
      <span>{known ? `${gib(used)} / ${gib(total)} GiB` : DASH}</span>
      {known && <meter aria-label={label} min={0} max={total} value={used} />}
    </div>
  )
}

/**
 * 硬件 readout beside the 训练记录 tab: polls `GET /hardware` every 2 s while a job is active, every 10 s
 * otherwise, only while the tab is shown and the browser page is visible.
 */
export default function HardwarePanel({ active }: { active: boolean }) {
  // Reads the job list JobShell polls (no fetch of its own) to pick the interval.
  const runs = useRuns(false)
  const busy = (runs.data ?? []).some(run => ACTIVE.includes(run.status))
  const hardware = useQuery({
    queryKey: ['training', 'hardware'], enabled: active,
    queryFn: ({ signal }) => apiFetch<Hardware>(ROOT + '/hardware', { signal }),
    refetchInterval: active ? (busy ? 2000 : 10_000) : false,
    refetchIntervalInBackground: false, // stops while the browser page is hidden
    retry: false,
  })
  // `gpu` is null both when unreadable and while another read is still running: keep the last reading.
  const [gpu, setGpu] = useState<Hardware['gpu']>(null)
  const next = hardware.data?.gpu
  if (next && next !== gpu) setGpu(next)
  const { cpu, memory } = hardware.data ?? { cpu: null, memory: null }
  if (!active) return null

  return (
    <aside className="training-panel training-hardware" aria-label="硬件状态">
      <h2>硬件</h2>
      {hardware.error && <small role="alert" className="training-error">读取失败：{hardware.error.message}</small>}
      <dl className="training-facts">
        <dt>训练卡</dt><dd>{gpu?.name ?? DASH}</dd>
        <dt>温度</dt><dd>{show(gpu?.temperature_c, ' °C')}</dd>
        <dt>负载</dt><dd>{show(gpu?.utilization_percent, '%')}</dd>
        <dt>功耗</dt><dd>{show(gpu?.power_w, ' W')} / {show(gpu?.power_limit_w, ' W')}</dd>
      </dl>
      <Bar label="显存" used={gpu?.memory_used_mib} total={gpu?.memory_total_mib} />
      <dl className="training-facts">
        <dt>CPU 负载</dt><dd>{cpu ? `${cpu.load_1m.toFixed(2)} / ${cpu.cores} 核` : DASH}</dd>
      </dl>
      <Bar label="内存" used={memory?.used_mib} total={memory?.total_mib} />
    </aside>
  )
}
