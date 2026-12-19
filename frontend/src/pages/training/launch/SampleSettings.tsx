import type { Dispatch, SetStateAction } from 'react'
import { sampleGroup, type SampleState, type SampleWhen } from '../launch'

const MAX_PROMPTS = 4
const SIZES = [512, 768, 1024]
const WHEN: { value: SampleWhen; label: string }[] = [
  { value: 'during', label: '训练中(每次保存 checkpoint 后)' }, { value: 'after', label: '训练完成后' },
]

type Props = {
  value: SampleState
  setValue: Dispatch<SetStateAction<SampleState>>
  /** Edit datasets: the groups picked for this run, the choices for 输入图取自. Null for a plain dataset. */
  groups: string[] | null
}

/**
 * 自动生成样图: when (during training, after each checkpoint, or after it), 1–4 prompts, seed, size and steps (and, for
 * edit datasets, which group feeds the inputs).
 */
export default function SampleSettings({ value, setValue, groups }: Props) {
  const patch = (change: Partial<SampleState>) => setValue(previous => ({ ...previous, ...change }))
  const setPrompt = (index: number, text: string) =>
    setValue(previous => ({ ...previous, prompts: previous.prompts.map((old, i) => i === index ? text : old) }))
  return (
    <section className="training-launch-card" aria-label="样图">
      <div className="training-card-title">
        <strong>样图</strong>
        <div className="training-chips" role="radiogroup" aria-label="出图时机">
          {WHEN.map(({ value: when, label }) => (
            <button type="button" role="radio" key={when} aria-checked={value.enabled && value.when === when}
              aria-pressed={value.enabled && value.when === when} title={label}
              onClick={() => patch({ enabled: true, when })}>{when === 'during' ? '训练中' : '训练完成后'}</button>
          ))}
          <button type="button" role="radio" aria-checked={!value.enabled} aria-pressed={!value.enabled}
            onClick={() => patch({ enabled: false })}>不出</button>
        </div>
      </div>
      {!value.enabled && <small className="training-hint">不自动出样图。训练完成后可在「效果预览」里手动对比。</small>}
      {value.enabled && (
        <>
          {value.prompts.map((prompt, index) => (
            <div className="training-toolbar" key={index}>
              <label>提示词 {index + 1}<input value={prompt} maxLength={2000} onChange={e => setPrompt(index, e.target.value)} /></label>
              {value.prompts.length > 1 && <button type="button" onClick={() =>
                setValue(previous => ({ ...previous, prompts: previous.prompts.filter((_, i) => i !== index) }))}>删除</button>}
            </div>
          ))}
          {value.prompts.length < MAX_PROMPTS && (
            <button type="button" onClick={() => patch({ prompts: [...value.prompts, ''] })}>添加提示词</button>
          )}
          <div className="training-params">
            <label>种子<input type="number" required value={value.seed} min={0} max={4294967295} step={1}
              onChange={e => patch({ seed: e.target.valueAsNumber })} /></label>
            <label>尺寸<select value={value.size} onChange={e => patch({ size: Number(e.target.value) })}>
              {SIZES.map(size => <option key={size} value={size}>{size}</option>)}</select></label>
            <label>步数<input type="number" required value={value.steps} min={5} max={50} step={1}
              onChange={e => patch({ steps: e.target.valueAsNumber })} /></label>
            {groups && (
              <label>输入图取自<select value={sampleGroup(value, groups)} onChange={e => patch({ group: e.target.value })}>
                {groups.map(key => <option key={key} value={key}>组 {key}</option>)}</select></label>
            )}
          </div>
        </>
      )}
      {value.enabled && <small className="training-hint">{value.when === 'during'
        ? '每保存一个 checkpoint,就用这些提示词各出一张,第一列是底模作对照'
        : '训练结束后按 checkpoint × 提示词出一张网格,第一列是底模作对照'}</small>}
    </section>
  )
}
