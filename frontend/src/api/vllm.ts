import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from './client'

export type VLLMConfig = {
  block_size?: string
  cache_dtype?: string
  enable_prefix_caching?: string
  gpu_memory_utilization?: string
  num_gpu_blocks?: string
}

export type VLLMStats = {
  running?: number
  waiting?: number
  kv_cache_usage_perc?: number
  prefix_cache_queries_total?: number
  prefix_cache_hits_total?: number
  prefix_cache_hit_rate?: number
  num_preemptions_total?: number
}

export type VLLMInstance = {
  name: string
  port: number
  healthy: boolean
  config: VLLMConfig
  stats: VLLMStats
  error: string | null
}

export type VLLMSnapshot = { instances: VLLMInstance[] }

export function useVLLMMetrics(opts?: { refetchInterval?: number }) {
  return useQuery({
    queryKey: ['observability', 'vllm'],
    queryFn: () => apiFetch<VLLMSnapshot>('/api/v1/observability/vllm'),
    // Default 3s — KV usage moves fast under load. Caller can override.
    refetchInterval: opts?.refetchInterval ?? 3_000,
    staleTime: 0,
    retry: false,
  })
}

// 与后端 _LAUNCH_PARAM_WHITELIST 一一对应。
// **刻意不含 gpu_memory_utilization / tensor_parallel_size** —— 后端会 400:
//   显存走 vram-budget(绝对 GiB,加载时按实际那张卡换算);tp 由放置决定。
// null = 清除该覆盖,回退 models.d 的 yaml 值。
export type LaunchParamsBody = {
  max_model_len?: number | null
  vram_reserve_mib?: number | null
  max_num_seqs?: number | null
  max_num_batched_tokens?: number | null
  enable_prefix_caching?: boolean | null
  dtype?: string | null
  quantization?: string | null
  /** GPU 1 让位时休眠代替杀进程(只有 vLLM 模型可设)。开启时必须有 sleep_ram_gb。 */
  sleep_on_yield?: boolean | null
  /** 休眠时占多少内存(GiB),休眠前据此查可用内存。 */
  sleep_ram_gb?: number | null
}

export interface LaunchParamsInfo {
  name: string
  /** 下次 load 会用的值(yaml 深合并 DB 覆盖后)。只含白名单内的键。 */
  effective: Record<string, unknown>
  /** models.d 的 yaml 原值(不叠覆盖),UI 显示「已覆盖为 X(yaml 默认 Y)」。 */
  defaults?: Record<string, unknown>
  /** effective 里哪几个键来自运行时覆盖(其余是 models.d 的 yaml 默认)。 */
  overridden: string[]
  /**
   * 该引擎的**适配器真吃得下**的键(判据是 `__init__` 的形参表,不是模型 type)。
   * 不在里面的控件一律不渲染 —— MOSS ASR / TTS 那几个引擎用 `**kwargs` 收尾,
   * 参数写得进库、GET 也报「已覆盖」,引擎行为却纹丝不动。空数组 = 没有可调项。
   */
  editable: string[]
  choices?: Record<string, number[]>
  reload_on_change?: boolean
  hint: string
}

export function useLaunchParams(name: string | null) {
  return useQuery({
    queryKey: ['launch-params', name],
    queryFn: () => apiFetch<LaunchParamsInfo>(`/api/v1/engines/${name}/launch-params`),
    enabled: !!name,
  })
}

export function useUpdateLaunchParams() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (params: { name: string; body: LaunchParamsBody; reload?: boolean }) =>
      apiFetch<{ name: string; params: object; applied: boolean; hint: string }>(
        `/api/v1/engines/${encodeURIComponent(params.name)}/launch-params${params.reload ? '?reload=true' : ''}`,
        { method: 'PATCH', body: JSON.stringify(params.body) },
      ),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['engines'] })
      qc.invalidateQueries({ queryKey: ['launch-params'] })
    },
  })
}
