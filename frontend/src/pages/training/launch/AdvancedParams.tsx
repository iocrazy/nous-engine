import type { Dispatch, SetStateAction } from 'react'
import { OPTIMIZERS, type AdvancedState, type LaunchParams, type Optimizer } from '../launch'

type Props = {
  params: LaunchParams
  setParams: Dispatch<SetStateAction<LaunchParams>>
  advanced: AdvancedState
  setAdvanced: Dispatch<SetStateAction<AdvancedState>>
  /** `resolutionProblem`: why the resolution cannot be sent, '' when it can. */
  resolutionProblem: string
}

const blankable = (raw: HTMLInputElement) => raw.value === '' ? null : raw.valueAsNumber

/** 高级参数, folded by default: the rest of the trainer's tunables, each defaulting to today's behaviour. */
export default function AdvancedParams({ params, setParams, advanced, setAdvanced, resolutionProblem }: Props) {
  const patch = (change: Partial<AdvancedState>) => setAdvanced(previous => ({ ...previous, ...change }))
  const setParam = (key: keyof LaunchParams, value: number) => setParams(previous => ({ ...previous, [key]: value }))
  return (
    <details>
      <summary>高级参数</summary>
      <div className="training-params">
        <label>学习率<input type="number" required value={params.learning_rate} min={0.00000001} max={0.01}
          step={0.00000001} onChange={e => setParam('learning_rate', e.target.valueAsNumber)} /></label>
        <label>每几步保存（0 为每轮）<input type="number" required value={params.save_steps} min={0} max={10000}
          step={1} onChange={e => setParam('save_steps', e.target.valueAsNumber)} /></label>
        <label>梯度累积<input type="number" required value={advanced.gradient_accumulation_steps} min={1} max={16}
          step={1} onChange={e => patch({ gradient_accumulation_steps: e.target.valueAsNumber })} /></label>
        <label>预热步数<input type="number" required value={advanced.warm_up_steps} min={0} max={1000}
          step={1} onChange={e => patch({ warm_up_steps: e.target.valueAsNumber })} /></label>
        <label>权重衰减<input type="number" required value={advanced.weight_decay} min={0} max={0.1}
          step="any" onChange={e => patch({ weight_decay: e.target.valueAsNumber })} /></label>
        <label>优化器<select value={advanced.optimizer}
          onChange={e => patch({ optimizer: e.target.value as Optimizer })}>
          {OPTIMIZERS.map(item => <option key={item.value} value={item.value}>{item.label}</option>)}
        </select></label>
        <label>数据加载线程数<input type="number" required value={advanced.dataset_num_workers} min={0} max={8}
          step={1} onChange={e => patch({ dataset_num_workers: e.target.valueAsNumber })} /></label>
        <label>只保留最近 N 个 checkpoint<input type="number" value={advanced.keep_checkpoints ?? ''} min={1} max={100}
          step={1} placeholder="全部保留" onChange={e => patch({ keep_checkpoints: blankable(e.target) })} /></label>
      </div>
      <fieldset className="training-resolution">
        <legend>分辨率策略</legend>
        <label className="training-check"><input type="radio" name="resolution" checked={!advanced.fixed}
          onChange={() => patch({ fixed: false })} />动态 · 保持宽高比</label>
        <label className="training-check"><input type="radio" name="resolution" checked={advanced.fixed}
          onChange={() => patch({ fixed: true, height: advanced.height ?? 1024, width: advanced.width ?? 1024 })} />固定</label>
        <div className="training-params">
          {advanced.fixed ? (
            <>
              <label>宽<input type="number" value={advanced.width ?? ''} min={256} max={2048} step={32}
                onChange={e => patch({ width: blankable(e.target) })} /></label>
              <label>高<input type="number" value={advanced.height ?? ''} min={256} max={2048} step={32}
                onChange={e => patch({ height: blankable(e.target) })} /></label>
            </>
          ) : (
            <>
              <label>最大像素数<input type="number" required value={params.max_pixels} min={65536} max={4194304}
                step={1} onChange={e => setParam('max_pixels', e.target.valueAsNumber)} /></label>
              <label>最小像素数<input type="number" value={advanced.min_pixels ?? ''} min={65536} max={params.max_pixels}
                step={1} placeholder="不限" onChange={e => patch({ min_pixels: blankable(e.target) })} /></label>
            </>
          )}
        </div>
        {resolutionProblem && <small className="training-error">{resolutionProblem}</small>}
      </fieldset>
      <label className="training-check"><input type="checkbox" checked={advanced.gradient_checkpointing_offload}
        onChange={e => patch({ gradient_checkpointing_offload: e.target.checked })} />梯度检查点卸载到内存</label>
    </details>
  )
}
