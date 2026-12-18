import { useState } from 'react'
import Compare from '../Compare'
import { ROOT, type Sample } from '../api'
import type { GroupRow } from './groups'

const VIEW_MODES = ['单图', '左右对照', '叠层', '滑块对比'] as const
type ViewMode = typeof VIEW_MODES[number]

type Props = {
  datasetId: string
  row: GroupRow
  slots: string[]
  caption: string
  setCaption: (caption: string) => void
  saving: boolean
  onSave: () => void
  /** null when the host has no caption model. */
  captioning: boolean | null
  onCaption: () => void
  deleting: boolean
  onDelete: () => void
  position: { index: number; total: number }
  onStep: (by: number) => void
}

/** Right column of an edit dataset: one group's inputs against its output, and the output's edit instruction. */
export default function GroupPreview({
  datasetId, row, slots, caption, setCaption, saving, onSave, captioning, onCaption, deleting, onDelete, position, onStep,
}: Props) {
  const [mode, setMode] = useState<ViewMode>('左右对照')
  const [against, setAgainst] = useState(1)
  const [divider, setDivider] = useState(50)
  const [opacity, setOpacity] = useState(50)
  const url = (sample: Sample) => `${ROOT}/datasets/${datasetId}/samples/${sample.id}`
  const output = row.cells[0][0] ?? null
  const inputs = slots.map((name, index) => ({ name: `输入 ${index + 1} · ${name}`, sample: row.cells[index + 1]?.[0] ?? null }))
  const slot = Math.min(against, slots.length)
  const input = inputs[slot - 1]?.sample ?? null
  const dirty = output !== null && caption !== output.caption
  const missing = (label: string) => <div className="training-missing-tile">缺少{label}</div>

  return (
    <aside className="training-inspector" aria-label="组预览">
      <div className="training-inspector-head">
        <div>
          <small className="training-eyebrow">组预览 · {position.index + 1} / {position.total}</small>
          <strong>第 {row.key} 组{output ? ` · ${output.name}` : ''}</strong>
          <small>{slots.length} 路输入 → 输出 · ← → 切换组</small>
        </div>
        <button type="button" className="training-danger" disabled={deleting} onClick={onDelete}>删除这一组</button>
      </div>
      {row.problems.length > 0 && <p className="training-error">{row.problems.join('、')}</p>}
      <div className="training-chips" role="group" aria-label="对比方式">
        {VIEW_MODES.map(item => <button type="button" key={item} aria-pressed={mode === item}
          onClick={() => setMode(item)}>{item}</button>)}
      </div>
      <div className="training-stage training-stage-group">
        {mode === '单图' && (output ? <img src={url(output)} alt="输出" /> : missing('输出'))}
        {mode === '左右对照' && (
          <div className="training-pair">
            <div className="training-pair-inputs">
              {inputs.map(item => (
                <figure key={item.name}>
                  {item.sample ? <img src={url(item.sample)} alt={item.name} /> : missing('输入')}
                  <figcaption>{item.name}</figcaption>
                </figure>
              ))}
            </div>
            <figure>
              {output ? <img src={url(output)} alt="输出" /> : missing('输出')}
              <figcaption>输出</figcaption>
            </figure>
          </div>
        )}
        {mode === '叠层' && (input && output ? (
          <div className="training-overlay">
            <img src={url(input)} alt={inputs[slot - 1].name} />
            <img src={url(output)} alt="输出" style={{ opacity: opacity / 100 }} />
          </div>
        ) : missing(input ? '输出' : '输入'))}
        {mode === '滑块对比' && (input && output
          ? <Compare base={url(input)} lora={url(output)} divider={divider} setDivider={setDivider}
            labels={[inputs[slot - 1].name, '输出']} sliderLabel="输入 / 输出" />
          : missing(input ? '输出' : '输入'))}
        {(mode === '单图' || mode === '左右对照') && <>
          <button type="button" aria-label="上一组" disabled={position.index === 0} onClick={() => onStep(-1)}>‹</button>
          <button type="button" aria-label="下一组" disabled={position.index >= position.total - 1}
            onClick={() => onStep(1)}>›</button>
        </>}
      </div>
      {mode === '叠层' && <label>输出不透明度 {opacity}%<input type="range" min={0} max={100} value={opacity}
        onChange={e => setOpacity(e.target.valueAsNumber)} /></label>}
      {(mode === '叠层' || mode === '滑块对比') && slots.length > 1 && (
        <label>对照的输入<select value={slot} onChange={e => setAgainst(Number(e.target.value))}>
          {inputs.map((item, index) => <option key={item.name} value={index + 1}>{item.name}</option>)}
        </select></label>
      )}
      <div className="training-inspector-row">
        <strong>编辑指令</strong>
        <small>{!output ? '先上传输出图' : dirty ? '未保存' : output.caption ? '已保存' : '还没有指令'}</small>
      </div>
      {output?.caption_error && <p className="training-error">上次反推失败:{output.caption_error}</p>}
      <textarea aria-label="编辑指令" rows={6} value={caption} maxLength={8000} disabled={!output}
        placeholder="例如:根据图 2 的场景,修复图 1 的缺损" onChange={e => setCaption(e.target.value)} />
      <div className="training-inspector-actions">
        <button type="button" disabled={!output || captioning !== false} onClick={onCaption}
          title={captioning === null ? '主机未配置反推模型' : undefined}>{captioning ? '生成中…' : 'AI 写指令'}</button>
        <button type="button" className="training-primary" disabled={!dirty || saving} onClick={onSave}>保存</button>
      </div>
      <small className="training-hint">← → 切换组 · ⌘S 保存</small>
    </aside>
  )
}
