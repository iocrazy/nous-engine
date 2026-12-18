import type { Dataset } from '../api'

export type ViewMode = 'grid' | 'list'

export function formatSize(size: number | null) {
  return size === null ? '—' : `${(size / 1024).toFixed(1)} KB`
}

/** 「普通 · 38 张」/「编辑 · 2 路输入 · 168 张」 */
export function datasetSummary(item: Dataset) {
  return item.mode === 'edit'
    ? `编辑 · ${item.slots?.length ?? 0} 路输入 · ${item.count} 张`
    : `普通 · ${item.count} 张`
}

