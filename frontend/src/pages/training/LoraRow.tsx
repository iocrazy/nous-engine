import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import { ROOT, type LoraLibrary, type Run, type RunDetail } from './api'
import { CHECKPOINT_FILE } from './launch'
import { checkpointLabel } from './samples'
import type { TesterLora } from './tester'

type RowProps = {
  index: number
  lora: TesterLora
  active: boolean
  sources: Run[]
  library: LoraLibrary | undefined
  onChange: (lora: TesterLora) => void
  onRemove: (() => void) | null
}

/** One LoRA: a checkpoint of a finished training run or a library file, and its strength. */
export default function LoraRow({ index, lora, active, sources, library, onChange, onRemove }: RowProps) {
  const detail = useQuery({
    queryKey: ['training', 'run', lora.run], enabled: active && lora.source === 'run' && Boolean(lora.run),
    queryFn: ({ signal }) => apiFetch<RunDetail>(ROOT + '/runs/' + lora.run, { signal }),
  })
  const checkpoints = (detail.data?.artifacts ?? []).filter(name => CHECKPOINT_FILE.test(name))
  const patch = (change: Partial<TesterLora>) => onChange({ ...lora, ...change })
  return (
    <fieldset className="training-tester-lora">
      <legend>LoRA {index + 1}</legend>
      <div className="training-segment">
        <label className="training-check"><input type="radio" name={`tester-source-${index}`}
          checked={lora.source === 'run'} onChange={() => patch({ source: 'run' })} />训练任务</label>
        <label className="training-check"><input type="radio" name={`tester-source-${index}`}
          checked={lora.source === 'file'} onChange={() => patch({ source: 'file' })} />LoRA 库</label>
      </div>
      {lora.source === 'run' ? (
        <div className="training-params">
          <label>训练任务<select value={lora.run} onChange={e => patch({ run: e.target.value, checkpoint: '' })}>
            <option value="">选择训练任务</option>
            {sources.map(run => <option key={run.id} value={run.id}>{run.name}</option>)}
          </select></label>
          <label>Checkpoint<select value={lora.checkpoint} disabled={!lora.run}
            onChange={e => patch({ checkpoint: e.target.value })}>
            <option value="">选择 checkpoint</option>
            {checkpoints.map(name => <option key={name} value={name}>{checkpointLabel(name)}</option>)}
          </select></label>
        </div>
      ) : library && !library.root_configured ? (
        <p>尚未配置 ComfyUI 的 LoRA 根目录</p>
      ) : (
        <label>LoRA 文件<select value={lora.file} onChange={e => patch({ file: e.target.value })}>
          <option value="">选择 LoRA 文件</option>
          {library?.items.map(item => <option key={item.file} value={item.file}>{item.file}</option>)}
        </select></label>
      )}
      <label>强度 {lora.strength.toFixed(2)}<input type="range" min={0} max={2} step={0.05} value={lora.strength}
        onChange={e => patch({ strength: e.target.valueAsNumber })} /></label>
      {onRemove && <button type="button" onClick={onRemove}>移除</button>}
    </fieldset>
  )
}
