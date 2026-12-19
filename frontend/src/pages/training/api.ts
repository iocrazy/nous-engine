import { useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'

export const ROOT = '/api/v1/training'
export const TABS = ['数据集', '发起训练', '训练记录', '效果预览', '模型与环境'] as const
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
/** A LoRA of a test run as the server stored it: a training checkpoint or a library file, with its strength. */
export type TestLora = { run?: string; checkpoint?: string; file?: string; strength: number }
/** One image column of a samples run: its file stem (`<stem>-p<prompt>.png`), checkpoint and LoRA strength. */
export type SampleColumn = { stem: string; checkpoint: string; strength: number }
export type Run = {
  id: string; name: string; status: string; total_steps: number; error: string | null;
  started_at: string | null; finished_at: string | null; kind: 'training' | 'preview' | 'samples' | 'test';
  /** null for test runs, which belong to no dataset. */
  dataset_id: string | null
  notes: string | null
  /** Training runs: the optimizer (null for other kinds); trigger word and checkpoint retention when set. */
  optimizer: string | null; trigger: string | null; keep_checkpoints: number | null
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
  /**
   * Sample runs: every column after the base one, in render order (a 网格对比 has one per checkpoint × strength), and
   * whether the run is a user's 网格对比 rather than a training's automatic samples.
   */
  columns?: SampleColumn[]; grid?: boolean;
  /** Test runs: the LoRAs stacked onto the base model. */
  loras?: TestLora[];
  /**
   * Training runs that render samples during training (null otherwise): the prompts, the columns (`base` unless the
   * run resumes from a LoRA, then one stem per checkpoint the trainer will save) and the images that exist.
   */
  live_samples?: LiveSamples | null;
}
/** `present`: the file names (`<stem>-p<prompt>.png`) that exist, in grid order; `done` is their count. */
export type LiveSamples = { prompts: string[]; stems: string[]; done: number; present: string[] }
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

/** `GET /runs/{id}/config`: the stored spec and the trainer's own training_args.json (null when absent). */
export type RunConfig = { spec: Record<string, unknown>; arguments: Record<string, unknown> | null }
export type Hardware = {
  gpu: {
    name: string | null; temperature_c: number | null; utilization_percent: number | null; power_w: number | null
    power_limit_w: number | null; fan_percent: number | null; memory_used_mib: number | null; memory_total_mib: number | null
  } | null
  cpu: { load_1m: number; cores: number }
  memory: { used_mib: number; total_mib: number } | null
}
export type LoraLibrary = { root_configured: boolean; items: { file: string; size: number; modified_at: string }[] }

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

/** The job list every studio tab shares (one cache entry; each caller decides whether it polls). */
/** The queue: whether it is paused, and the queued run ids in the order they will start. */
export type Queue = { paused: boolean; order: string[] }

export function useQueue(enabled: boolean, refetchInterval: number | false = false) {
  return useQuery({
    queryKey: ['training', 'queue'], enabled,
    queryFn: ({ signal }) => apiFetch<Queue>(ROOT + '/queue', { signal }), refetchInterval,
  })
}

export function useRuns(enabled: boolean, refetchInterval: number | false = false) {
  return useQuery({
    queryKey: ['training', 'runs'], enabled,
    queryFn: ({ signal }) => apiFetch<Run[]>(ROOT + '/runs', { signal }), refetchInterval,
  })
}

/**
 * Poll interval for a run's config: a training run writes its training_args.json only after it starts, so keep asking
 * every 5 s while the run is active and the trainer's arguments are still missing; stop otherwise.
 */
export function configRefetchMs(run: { kind: string; status: string }, config: RunConfig | undefined): number | false {
  return run.kind === 'training' && ACTIVE.includes(run.status) && !config?.arguments ? 5000 : false
}

/**
 * Keyed on the status too, and polled while an active training run has no trainer arguments yet: the trainer writes its
 * training_args.json only some time after the run turns `running`. The same run's previous data stays shown while a
 * new key loads.
 */
export function useRunConfig(run: { id: string; status: string; kind: string }, enabled: boolean) {
  return useQuery({
    queryKey: ['training', 'run-config', run.id, run.status], enabled,
    queryFn: ({ signal }) => apiFetch<RunConfig>(ROOT + `/runs/${run.id}/config`, { signal }),
    staleTime: 30_000,
    // Keep the previous status's data while the new key loads, but never another run's (LossChart is not keyed by run).
    placeholderData: (previous, previousQuery) => previousQuery?.queryKey[2] === run.id ? previous : undefined,
    refetchInterval: query => configRefetchMs(run, query.state.data),
  })
}
