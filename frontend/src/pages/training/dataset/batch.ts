import { NousApiError } from '../../../api/errors'
import { request } from '../api'

export type BatchBody =
  | { action: 'rename'; prefix: string; start: number; digits: number }
  | { action: 'move'; folder_id: string | null }
  | { action: 'delete' }
  | { action: 'reorder' }
  | { action: 'caption_edit'; prefix: string; suffix: string; find: string; replace: string }
  | { action: 'regroup'; group_key: string | null }

/**
 * Pre-checked samples after 查找相似: all but the first of each group in a plain dataset; nothing in an edit
 * dataset, where one input image may be shared by several groups.
 */
export function defaultDedupeChecked(groups: string[][], edit: boolean): Set<string> {
  return new Set(edit ? [] : groups.flatMap(group => group.slice(1)))
}

/** The only caller of the batch endpoint. */
export function postBatch(datasetId: string, sampleIds: string[], body: BatchBody) {
  return request<{ affected: number }>(`/datasets/${datasetId}/samples/batch`, 'POST', { ...body, sample_ids: sampleIds })
}

export type ErrorDetail = {
  message?: string; conflicts?: string[]; duplicate_of?: string
  /** 422 of `POST /runs` for an edit dataset: every untrainable group with its reasons. */
  groups?: { key: string; problems: string[] }[]
}

/** Structured `detail` of an error body (rename conflicts, duplicate upload, untrainable groups); `{}` otherwise. */
export function errorDetail(error: unknown): ErrorDetail {
  if (!(error instanceof NousApiError)) return {}
  const detail = (error.body as { detail?: unknown } | null)?.detail
  return detail && typeof detail === 'object' ? detail as ErrorDetail : {}
}

/** Same rule as the server: prefix + number padded to `digits` + original extension. */
export function previewNames(names: string[], prefix: string, start: number, digits: number, count = 3): string[] {
  return names.slice(0, count).map((name, index) => {
    const dot = name.lastIndexOf('.')
    const ext = dot > 0 && dot < name.length - 1 ? name.slice(dot) : ''
    return `${prefix}${String(start + index).padStart(digits, '0')}${ext}`
  })
}
