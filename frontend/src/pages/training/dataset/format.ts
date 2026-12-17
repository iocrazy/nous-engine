import type { Sample } from '../api'

export type ViewMode = 'grid' | 'list'

export function captionState(sample: Sample) {
  return sample.caption_error ? '反推失败' : sample.caption ? '已标注' : '待标注'
}

export function formatSize(size: number | null) {
  return size === null ? '—' : `${(size / 1024).toFixed(1)} KB`
}
