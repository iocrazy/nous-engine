import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from './client'

// ---------- shared types ----------

export interface ComfyExposedParam {
  key: string
  label?: string
  type?: string
  default?: unknown
  min?: number
  max?: number
  step?: number
  options?: unknown[]
  required?: boolean
  random?: boolean
  visible_when?: Record<string, boolean | string | (boolean | string)[]> | null
  required_when?: Record<string, boolean | string | (boolean | string)[]> | null
  widget?: 'radio' | null
  hidden?: boolean
  multiple?: boolean
  /** 选项依赖:本字段的选项清单随**另一个 exposed_param 的当前值**变(写它的 key)。 */
  options_depends_on?: string | null
  /** 去哪儿取那份清单。目前只有 `comfy_styles`(ComfyUI-Easy-Use 风格清单)。 */
  options_source?: 'comfy_styles' | null
  /** 文件类可选参数:调用方没传时,桥把它的 LoadImage 连同只为它服务的下游支路从图里剪掉
   *  (而不是把模板里的占位图喂进模型)。只对文件类、非必填字段有效,后端校验。 */
  omit_when_empty?: boolean
  comfy_node_id: string
  comfy_input: string
}

export interface ComfyTemplateRow {
  id: string
  name: string
  service_name: string | null
  node_count: number
  exposed_count: number
}

export interface ComfyCanvasLayout {
  nodes: { id: string; type: string; pos: [number, number] }[]
  groups: { title: string; bounding: [number, number, number, number] }[]
  source?: Record<string, unknown>
}

export interface ComfyTemplateUpdate {
  workflow?: Record<string, unknown>
  canvas_layout?: ComfyCanvasLayout
  revision?: string
  mapping?: { exposed_params: ComfyExposedParam[] }
}

export interface ComfyTemplateChanges {
  added: string[]
  removed: string[]
  changed_classes: string[]
  changed_inputs: string[]
  stale_keys: string[]
}

export interface ComfyTemplateDetail {
  id: string
  name: string
  service_name: string
  workflow_json: Record<string, unknown>
  canvas_layout?: ComfyCanvasLayout | null
  revision?: string
  stale_keys?: string[]
  exposed_params: ComfyExposedParam[]
}

export interface CreateComfyTemplateResult {
  id: string
  name: string
  service_name: string
  node_count: number
}

export interface ComfyDevice {
  name: string
  type: string
  index: number
  vram_total: number
  vram_free: number
  /** **整卡**已用(vram_total - vram_free)——含同卡其它进程,不是 ComfyUI 占的。 */
  vram_used: number
  /** **ComfyUI 自占**(torch reserved)——「释放显存」能动的只有这部分。 */
  comfy_used: number
  torch_vram_total: number
}

export interface ComfyHealth {
  online: boolean
  queue_depth: number
  version: string
  base_url: string
  timeout_s: number
  process_rss_bytes?: number | null
  running_render?: { task_id: string | number; held_seconds: number } | null
  /** 后端恒返回此键(sidecar 离线时为 [])——不设 optional,否则漏字段的 mock/调用方
   *  不会被类型检查逮到(vram-panel 交付时因文件被占用临时放宽,现收紧)。 */
  devices: ComfyDevice[]
}

export interface FreeComfyVramResult {
  ok: boolean
  /** 显存是否已真降下来。ComfyUI 的 /free 是异步的(只设 flag,worker 唤醒后才卸载),
   *  后端轮询至多 6s;超时仍未降则 false —— 此时 UI 该说"已触发,可能仍在进行"。 */
  settled: boolean
  /** 本次实际归还的字节数(未落定时为 0)。 */
  freed_bytes: number
  devices: ComfyDevice[]
}

// ---------- calls ----------

export function createComfyTemplate(
  name: string,
  workflow: Record<string, unknown>,
): Promise<CreateComfyTemplateResult> {
  return apiFetch<CreateComfyTemplateResult>('/api/v1/comfy-templates', {
    method: 'POST',
    body: JSON.stringify({ name, workflow }),
  })
}

export function putMapping(
  id: string | number,
  exposedParams: ComfyExposedParam[],
  revision?: string,
): Promise<{ ok: boolean; revision?: string }> {
  return apiFetch<{ ok: boolean; revision?: string }>(`/api/v1/comfy-templates/${id}/mapping`, {
    method: 'PUT',
    body: JSON.stringify({ exposed_params: exposedParams, revision }),
  })
}

export function getComfyTemplate(id: string | number): Promise<ComfyTemplateDetail> {
  return apiFetch<ComfyTemplateDetail>(`/api/v1/comfy-templates/${id}`)
}

export function listComfyTemplates(): Promise<ComfyTemplateRow[]> {
  return apiFetch<ComfyTemplateRow[]>('/api/v1/comfy-templates')
}

export function previewComfyTemplateUpdate(
  id: string | number,
  update: ComfyTemplateUpdate,
): Promise<ComfyTemplateChanges> {
  return apiFetch(`/api/v1/comfy-templates/${id}/preview`, {
    method: 'POST',
    body: JSON.stringify(update),
  })
}

export function reuploadComfyTemplate(
  id: string | number,
  update: ComfyTemplateUpdate,
): Promise<{ stale_keys: string[]; revision?: string; has_canvas_source?: boolean }> {
  return apiFetch(`/api/v1/comfy-templates/${id}`, {
    method: 'PUT',
    body: JSON.stringify(update),
  })
}

export function getComfyHealth(): Promise<ComfyHealth> {
  return apiFetch<ComfyHealth>('/api/v1/comfy/health')
}

export function useComfyHealth() {
  return useQuery({
    queryKey: ['comfy-health'],
    queryFn: getComfyHealth,
    refetchInterval: 15_000,
    retry: false,
    refetchOnWindowFocus: false,
  })
}

async function restartComfyAndVerify(): Promise<boolean> {
  const request = await apiFetch<{
    previous_pid: number | null
    requested_at: number
    was_online: boolean
  }>('/api/v1/comfy/restart', {
    method: 'POST',
    headers: { 'X-Nous-Action': 'restart-comfyui' },
  })
  if (!request.requested_at || (request.previous_pid == null && request.was_online)) return false

  const deadline = Date.now() + 90_000
  for (let remaining = deadline - Date.now(); remaining > 0; remaining = deadline - Date.now()) {
    const status = await apiFetch<{
      ready: boolean
      main_pid: number | null
      checked_at: number
    }>('/api/v1/comfy/restart', {
      cache: 'no-store',
      signal: AbortSignal.timeout(Math.min(5_000, remaining)),
    }).catch(() => undefined)
    if (status?.ready && status.main_pid && status.main_pid !== request.previous_pid
      && status.checked_at >= request.requested_at) return true
    await new Promise((resolve) => setTimeout(resolve, 2_000))
  }
  return false
}

export function useRestartComfy() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: restartComfyAndVerify,
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: ['health'] })
      void queryClient.invalidateQueries({ queryKey: ['comfy-health'] })
      void queryClient.invalidateQueries({ queryKey: ['status-snapshot'] })
      void queryClient.invalidateQueries({ queryKey: ['status-connections'] })
    },
  })
}

export function getObjectInfo(): Promise<Record<string, unknown>> {
  return apiFetch<Record<string, unknown>>('/api/v1/comfy/object-info')
}

export function getComfyLoras(): Promise<string[]> {
  return apiFetch<string[]>('/api/v1/comfy/loras', { cache: 'no-store' })
}

export function freeComfyVram(options?: { idleOnly: boolean }): Promise<FreeComfyVramResult> {
  const query = options?.idleOnly ? '?idle_only=true' : ''
  return apiFetch<FreeComfyVramResult>(`/api/v1/comfy/free${query}`, { method: 'POST' })
}


export function useFreeComfyCache() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => freeComfyVram({ idleOnly: true }),
    onSettled: () => Promise.all([
      queryClient.invalidateQueries({ queryKey: ['comfy-health'] }),
      queryClient.invalidateQueries({ queryKey: ['monitor', 'stats'] }),
    ]),
  })
}

// ---------- 动态选项(选项依赖)----------

/** `GET /api/v1/comfy/styles` 归一后的选项项 —— 与 exposed_params.options 同形。 */
export interface ComfyStyleOption {
  value: string
  label?: string
  image?: string
}

export function getComfyStyles(pack: string): Promise<{ pack: string; options: ComfyStyleOption[] }> {
  return apiFetch(`/api/v1/comfy/styles?pack=${encodeURIComponent(pack)}`)
}

/** 某个风格包的风格清单。`pack` 为空(还没选包)时不发请求。
 *
 *  queryKey 带上 pack —— 切包就是换一个缓存条目,来回切不会重复打 sidecar。
 *  `retry: false`:sidecar 离线时立刻让 UI 退回静态清单,而不是转三次圈才认输。 */
export function useComfyStyles(pack: string | undefined) {
  return useQuery({
    queryKey: ['comfy-styles', pack],
    queryFn: () => getComfyStyles(pack as string),
    enabled: Boolean(pack),
    staleTime: 5 * 60_000,
    retry: false,
  })
}

export interface ComfySyncState {
  path: string
  revision: string
  fields: string[]
  automatic: boolean
  error: string | null
  history: { at: string; fields: string[] }[]
}

interface SyncPreview {
  digest: string
  fields: Record<string, { title: string; current: unknown; incoming: unknown; blocked?: string }>
}

const syncUrl = (id: string) => `/api/v1/comfy-templates/${id}/sync`

export function getSyncState(id: string) {
  return apiFetch<ComfySyncState>(syncUrl(id))
}

export function listSavedWorkflows(id: string) {
  return apiFetch<string[]>(syncUrl(id) + '/files')
}

export function previewSavedWorkflow(id: string, revision: string, path: string) {
  return apiFetch<SyncPreview>(syncUrl(id), {
    method: 'POST', body: JSON.stringify({ action: 'preview', revision, path }),
  })
}

export type SyncAction = 'apply' | 'bind' | 'disconnect' | 'undo'

export function changeWorkflowSync(id: string, body: {
  action: SyncAction; revision: string; path: string; fields: string[]; automatic: boolean; digest?: string
}) {
  return apiFetch<{ revision: string }>(syncUrl(id), { method: 'POST', body: JSON.stringify(body) })
}
