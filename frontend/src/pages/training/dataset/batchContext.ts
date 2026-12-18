import type { Folder, Sample } from '../api'
import type { SortMode } from './selection'

/** What every BatchPanel tab needs; built once in DatasetTab. */
export type BatchContext = {
  datasetId: string
  /** Picked samples that still exist, in current display order. */
  targets: Sample[]
  /** Every sample of the dataset in the current sort order (ignores folder and filters). */
  displayIds: string[]
  samples: Sample[]
  folders: Folder[]
  /** Whether the studio's dataset tab is the one on screen; heavy rendering waits for it. */
  active: boolean
  setPicked: (ids: string[]) => void
  /** Drop these ids from the picked list (after they were deleted). */
  dropPicked: (ids: string[]) => void
  setStatus: (status: string) => void
  setSortMode: (mode: SortMode) => void
  refresh: () => Promise<unknown>
  onFail: (error: Error | null) => void
  /** Hint shown when `targets` is empty; defaults to NEED_PICK. */
  needPick?: string
}

export const NEED_PICK = '先选择素材'
