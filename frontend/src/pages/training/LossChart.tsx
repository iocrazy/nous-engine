import { useMemo, useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useRunConfig, type RunDetail } from './api'
import { learningRate, lrSettings, smooth } from './loss'

type Props = {
  /** A training run; its learning-rate settings come from its stored spec (old runs: the defaults). */
  run: RunDetail
  viewing: boolean
}

const TOOLTIP = { color: 'var(--text)', background: 'var(--card)', borderColor: 'var(--border)' }
const format = (value: unknown) => typeof value === 'number' ? String(Number(value.toPrecision(4))) : String(value)

/** Training loss: raw (faint) and smoothed lines, optionally a log scale and the learning rate on a right axis. */
export default function LossChart({ run, viewing }: Props) {
  const config = useRunConfig(run, viewing)
  const { lr, warmUp, accumulation } = lrSettings(config.data?.spec)
  const points = run.loss
  const [factor, setFactor] = useState(0.6)
  const [log, setLog] = useState(false)
  const [showLr, setShowLr] = useState(false)
  const data = useMemo(() => smooth(points, factor).map(point => ({
    ...point,
    // A log axis cannot place 0 or below: leave those points out rather than break the scale.
    ...(log ? { loss: point.loss > 0 ? point.loss : null, smoothed: point.smoothed > 0 ? point.smoothed : null } : {}),
    lr: learningRate(point.step, lr, warmUp, accumulation),
  })), [points, factor, log, lr, warmUp, accumulation])

  return (
    <div className="training-loss" aria-label="训练 Loss 曲线">
      <div className="training-toolbar">
        <label>平滑度 {factor.toFixed(2)}<input type="range" min={0} max={0.99} step={0.01} value={factor}
          onChange={e => setFactor(e.target.valueAsNumber)} /></label>
        <label className="training-check"><input type="checkbox" checked={log}
          onChange={e => setLog(e.target.checked)} />对数坐标</label>
        <label className="training-check"><input type="checkbox" checked={showLr}
          onChange={e => setShowLr(e.target.checked)} />学习率</label>
      </div>
      <ResponsiveContainer height={220} width="100%">
        <LineChart data={data}>
          <CartesianGrid stroke="var(--border)" />
          <XAxis dataKey="step" />
          <YAxis yAxisId="loss" scale={log ? 'log' : 'auto'} domain={['auto', 'auto']} width={56}
            allowDataOverflow={log} tickFormatter={format} />
          {showLr && <YAxis yAxisId="lr" orientation="right" domain={[0, 'auto']} width={64} tickFormatter={format} />}
          <Tooltip contentStyle={TOOLTIP} formatter={format} />
          <Legend />
          <Line yAxisId="loss" dataKey="loss" name="Loss" stroke="var(--accent)" strokeOpacity={0.3} dot={false}
            isAnimationActive={false} connectNulls />
          <Line yAxisId="loss" dataKey="smoothed" name="平滑" stroke="var(--accent)" strokeWidth={2} dot={false}
            isAnimationActive={false} connectNulls />
          {showLr && <Line yAxisId="lr" dataKey="lr" name="学习率" stroke="var(--muted)" strokeDasharray="4 3"
            dot={false} isAnimationActive={false} />}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
