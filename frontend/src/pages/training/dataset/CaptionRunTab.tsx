import { useEffect, useRef, useState } from 'react'
import { confirmDialog } from '../../../stores/confirm'
import { request } from '../api'
import { NEED_PICK, type BatchContext } from './batchContext'
import { runPool } from './pool'

type Counts = { saved: number; skipped: number; failed: number; total: number }

export const IMAGE_INSTRUCTION = '描述画面主体、环境、构图和光线，输出适用于图片训练的简洁描述。'

export default function CaptionRunTab({ ctx, model, onBusy, defaultInstruction = IMAGE_INSTRUCTION, listFailures = false }: {
  ctx: BatchContext
  /** Caption model identifier, or null when the host has none configured. */
  model: string | null
  onBusy: (busy: boolean) => void
  defaultInstruction?: string
  /** List each failed sample with the server's message (edit datasets: incomplete inputs are not stored as caption_error). */
  listFailures?: boolean
}) {
  const [instruction, setInstruction] = useState(defaultInstruction)
  const [failures, setFailures] = useState<string[]>([])
  const [overwrite, setOverwrite] = useState(false)
  const [concurrency, setConcurrency] = useState(1)
  const [running, setRunning] = useState(false)
  const [counts, setCounts] = useState<Counts | null>(null)
  const controller = useRef<AbortController | null>(null)
  const { datasetId, refresh, onFail } = ctx
  const failedIds = ctx.samples.filter(sample => sample.caption_error).map(sample => sample.id)
  const safeConcurrency = Math.min(8, Math.max(1, Math.floor(concurrency) || 1))

  // Leaving the page must not keep firing requests.
  useEffect(() => () => controller.current?.abort(), [])

  async function run(ids: string[]) {
    if (overwrite && !await confirmDialog({
      message: `重新生成所选 ${ids.length} 张素材的描述？`, confirmText: '覆盖描述',
    })) return
    const abort = new AbortController()
    controller.current = abort
    const progress: Counts = { saved: 0, skipped: 0, failed: 0, total: ids.length }
    setRunning(true)
    onBusy(true)
    onFail(null)
    // Plain datasets never show the list (their failures are stored as caption_error), so do not collect it.
    if (listFailures) setFailures([])
    setCounts({ ...progress })
    const names = new Map(ctx.samples.map(sample => [sample.id, sample.name]))
    try {
      await runPool(ids, safeConcurrency, async id => {
        try {
          const result = await request<{ state: 'saved' | 'skipped' }>(
            `/datasets/${datasetId}/samples/${id}/caption`, 'POST', { instruction, overwrite })
          progress[result.state === 'saved' ? 'saved' : 'skipped']++
        } catch (err) {
          progress.failed++
          if (listFailures) setFailures(current => [...current, `${names.get(id) ?? id} · ${(err as Error).message}`])
        }
        setCounts({ ...progress })
      }, abort.signal)
    } finally {
      setRunning(false)
      onBusy(false)
      await refresh()
    }
  }

  function retryFailed() {
    ctx.setPicked(failedIds)
    void run(failedIds)
  }

  const ids = ctx.targets.map(sample => sample.id)
  const blocked = !model || !instruction.trim() || running
  return (
    <div className="training-batch-body">
      {!model && <p>主机未配置反推模型（NOUS_TRAINING_CAPTION_MODEL）。</p>}
      {model && <p>反推模型：{model}</p>}
      <label>描述指令<textarea value={instruction} maxLength={1200} disabled={running}
        onChange={e => setInstruction(e.target.value)} /></label>
      <div className="training-toolbar">
        <label className="training-check"><input type="checkbox" checked={overwrite} disabled={running}
          onChange={e => setOverwrite(e.target.checked)} />覆盖已有描述</label>
        <label>并发数（1–8）<input type="number" min={1} max={8} value={concurrency} disabled={running}
          onChange={e => setConcurrency(Number(e.target.value))} /></label>
      </div>
      <div className="training-toolbar">
        <button disabled={blocked || !ids.length} onClick={() => void run(ids)}>标注所选 {ids.length} 张</button>
        <button disabled={!running} onClick={() => controller.current?.abort()}>停止</button>
        <button disabled={blocked || !failedIds.length} onClick={retryFailed}>仅重试失败项（{failedIds.length}）</button>
        {!ids.length && <small>{ctx.needPick ?? NEED_PICK}</small>}
      </div>
      {counts && <p role="status">已标注 {counts.saved} · 跳过 {counts.skipped} · 失败 {counts.failed} / {counts.total}</p>}
      {listFailures && failures.length > 0 && (
        <ul aria-label="反推失败明细" className="training-error">{failures.map((line, index) => <li key={index}>{line}</li>)}</ul>
      )}
    </div>
  )
}
