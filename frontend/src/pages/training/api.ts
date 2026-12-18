import { useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'

export const ROOT = '/api/v1/training'
export const TABS = ['数据集', '模型与目录', '发起训练', '训练记录', '效果预览'] as const
export type Tab = typeof TABS[number]
export const RUN_STATUS: Record<string, string> = {
  queued: '排队中', preparing: '准备数据', running: '训练中', completed: '已完成',
  failed: '失败', interrupted: '已中断', cancelling: '正在取消', cancelled: '已取消',
}
export const ACTIVE = ['queued', 'preparing', 'running', 'cancelling']
/** Stopped runs that `POST /runs/{id}/retry` accepts. */
export const RETRYABLE = ['failed', 'interrupted', 'cancelled']

export type DatasetMode = 'image' | 'edit'
export type Dataset = { id: string; name: string; count: number; mode: DatasetMode; slots: string[] | null }
export type Folder = { id: string; name: string; count: number }
export type Sample = {
  id: string; name: string; caption: string; width: number; height: number;
  folder_id: string | null; position: number; size: number | null; caption_error: string | null;
  created_at: string;
  /** Edit datasets: 0 = output, 1..n = input slot; null in plain datasets. */
  slot: number | null; group_key: string | null; stem: string;
}
/** One edit-dataset group as the server derives it; `problems` are ready-to-display reasons. */
export type Group = { key: string; output: Sample | null; inputs: (Sample | null)[]; problems: string[] }
export type DatasetDetail = Dataset & { samples: Sample[]; folders: Folder[]; groups?: Group[] }
export type Run = {
  id: string; name: string; status: string; total_steps: number; error: string | null;
  started_at: string | null; finished_at: string | null; kind: 'training' | 'preview' | 'samples';
  checkpoint: string | null; prompt: string | null; seed: number | null; published: string | null;
  /** Preview: the training run it compares; retried training: the run it was retried from. */
  source_run: string | null;
  /** A preview reports `image` itself; its source run tells whether it belongs to an edit training. */
  mode: DatasetMode;
  /** Edit training runs: group keys in snapshot order; [] for every other run. */
  groups: string[];
  /** Training runs: the LoRA rank, the checkpoint it resumed from, and its latest auto-sample run. */
  rank: number | null; resume: { run: string; checkpoint: string } | null; samples_run: string | null;
  /** Sample runs: the prompts and the checkpoints (training order) they render. */
  prompts?: string[]; checkpoints?: string[];
}
export type RunDetail = Run & { step: number; log: string; artifacts: string[]; loss: { step: number; loss: number }[] }
export type Download = {
  id: string | null; state: string | null; source: string | null; error: string | null;
  bytes: number; total_bytes: number; available_bytes: number | null; target: string | null;
}
export type Environment = {
  can_queue: boolean; recipe: string; trainer: string; revision: string; model_path: string | null; missing: string[];
  trainer_path: string | null; trainer_error: string | null; gpu_error: string | null;
  storage_error: string | null; free_bytes: number | null;
  gpu: { name: string; free_mib: number; total_mib: number } | null;
}

export function request<T>(path: string, method: string, body?: unknown) {
  return apiFetch<T>(ROOT + path, {
    method, body: body instanceof FormData ? body : body === undefined ? undefined : JSON.stringify(body),
  })
}

/** Tabs report their current error to the shell, which renders the one banner above the tab body. */
export function useReportError(onError: (error: Error | null) => void, error: Error | null | undefined) {
  useEffect(() => {
    onError(error ?? null)
    return () => onError(null)
  }, [onError, error])
}

export function useDatasetDetail(datasetId: string) {
  return useQuery({
    queryKey: ['training', 'dataset', datasetId], enabled: Boolean(datasetId),
    queryFn: () => apiFetch<DatasetDetail>(ROOT + '/datasets/' + datasetId),
  })
}

export function useEnvironment(enabled: boolean) {
  return useQuery({
    queryKey: ['training', 'preflight'], enabled,
    queryFn: ({ signal }) => apiFetch<Environment>(ROOT + '/preflight', { signal }),
    staleTime: 30_000, refetchOnWindowFocus: false, retry: false,
  })
}
