import type { UseQueryResult } from '@tanstack/react-query'
import type { Environment } from './api'

/** The preflight facts; `bare` drops the heading and the re-check button (the launch page has its own). */
export default function EnvironmentPanel({ check, bare = false }: { check: UseQueryResult<Environment>; bare?: boolean }) {
  return (
    <section className="training-panel">
      {!bare && <div className="training-toolbar">
        <h2>Qwen-Image-2.1 · 训练环境</h2>
        <button onClick={() => void check.refetch()} disabled={check.isFetching}>
          {check.isFetching ? '正在检查…' : '检查训练环境'}
        </button>
      </div>}
      {check.data && (
        <dl className="training-facts">
          <dt>模型目录</dt><dd>{check.data.model_path ?? '模型组件未就绪'}</dd>
          {check.data.missing.length > 0 && <><dt>缺少组件</dt><dd>{check.data.missing.join('、')}</dd></>}
          <dt>DiffSynth-Studio</dt><dd>{check.data.trainer_error ?? check.data.trainer_path}</dd>
          <dt>训练 GPU</dt><dd>{check.data.gpu?.name ?? '未配置'} {check.data.gpu &&
            `· 可用 ${(check.data.gpu.free_mib / 1024).toFixed(1)} GiB / ${(check.data.gpu.total_mib / 1024).toFixed(1)} GiB`}</dd>
          {check.data.gpu_error && <><dt>GPU 状态</dt><dd>{check.data.gpu_error}</dd></>}
          <dt>存储</dt><dd>{check.data.storage_error ?? `可用 ${((check.data.free_bytes ?? 0) / 1024 ** 3).toFixed(1)} GiB`}</dd>
        </dl>
      )}
    </section>
  )
}
