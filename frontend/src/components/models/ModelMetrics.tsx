import type { ModelMetrics } from '../../api/modelMetrics'

const labels = ['实际显存', '并发', '单路上下文', 'KV 缓存']
const tips = [
  '模型进程占用的 GPU 显存，多卡合计，包含已分配的缓存',
  '运行中 / 并发上限，等待中的请求单独计数',
  '每条序列的上下文上限（tokens）',
  '共享缓存容量（tokens）及当前使用率，已分配的缓存计入显存',
]

export function MetricHeaders() {
  return labels.map((label, i) => (
    <th scope="col" className="whitespace-nowrap px-2 py-2 font-medium" key={label} title={tips[i]}>{label}</th>
  ))
}

function tokens(value?: number) {
  if (value == null) return '—'
  return value && value % 1024 === 0 ? `${value / 1024}K` : value.toLocaleString('en-US')
}

export function ModelMetricsView({ metrics: m, card = false }: { metrics?: ModelMetrics; card?: boolean }) {
  const fraction = m?.kv_fraction
  const percent = fraction == null ? null : fraction > 0 && fraction < 0.001 ? '<0.1%' : `${Number((fraction * 100).toFixed(1))}%`
  const capacity = m?.kv_tokens
  const concurrency = m?.running == null
    ? m?.limit != null ? `上限 ${m.limit}` : '—'
    : `${m.running} / ${m.limit ?? '—'}`
  const values = [
    m?.vram_mib != null ? `${(m.vram_mib / 1024).toFixed(2)} GiB` : '—',
    concurrency,
    tokens(m?.context),
    m?.kv_applicable === false ? '不适用' : [capacity != null && tokens(capacity), percent].filter(Boolean).join(' · ') || (m ? '未提供' : '—'),
  ]
  const cells = values.map((value, i) => {
    const title = i === 3 && capacity != null ? `${tips[i]}（${capacity.toLocaleString('en-US')} tokens）` : tips[i]
    const content = <>{value}{i === 1 && !!m?.waiting && <span className="ml-1" style={{ color: 'var(--warn)' }}>排队 {m.waiting}</span>}</>
    return card ? (
      <div key={labels[i]} title={title}>
        <dt style={{ color: 'var(--muted)' }}>{labels[i]}</dt>
        <dd className="tabular-nums font-medium">{content}</dd>
      </div>
    ) : (
      <td key={labels[i]} className="px-2 py-2.5 tabular-nums whitespace-nowrap" title={title}>{content}</td>
    )
  })
  return card ? (
    <dl className="mt-2 grid grid-cols-2 gap-x-2 gap-y-1 border-t pt-2 text-xs" style={{ borderColor: 'var(--border)' }}>{cells}</dl>
  ) : <>{cells}</>
}
