import type { Group, Sample } from '../api'
import { naturalCompare } from './selection'

/** The server's reason for an output without a caption; launch can still accept it (`allow_blank`). */
export const MISSING_CAPTION = '缺少描述'

/**
 * Slot for a top-level folder of an imported directory: `output` / `输出` → 0, `input_<n>` or the n-th slot's
 * name → n; anything else (or an `input_<n>` beyond the slot count) → null.
 */
export function slotForFolder(path: string, slots: string[]): number | null {
  const name = path.trim()
  const lower = name.toLowerCase()
  if (lower === 'output' || name === '输出') return 0
  const numbered = /^input_([0-9]+)$/.exec(lower)
  if (numbered) {
    const n = Number(numbered[1])
    return n >= 1 && n <= slots.length ? n : null
  }
  const index = slots.indexOf(name)
  return index >= 0 ? index + 1 : null
}

/**
 * Same rule as the server (`training_groups.derive_key`): the stem up to the first `_`, or all of it
 * (also when that part is empty, i.e. the stem starts with `_`).
 */
export function deriveKey(stem: string): string {
  return stem.split('_')[0] || stem
}

function keyOf(sample: Sample): string {
  return sample.group_key || deriveKey(sample.stem)
}

export type GroupRow = {
  key: string
  /** `cells[0]` = outputs, `cells[n]` = samples of input slot n; a cell may hold more than one sample. */
  cells: Sample[][]
  problems: string[]
}

/**
 * Rows of the group grid in natural key order. The server's `Group` names only the first sample per slot;
 * the cells carry every sample so a second upload into the same slot is visible and can be moved away.
 */
export function groupRows(groups: Group[], samples: Sample[], slotCount: number): GroupRow[] {
  const members = new Map<string, Sample[]>()
  for (const sample of samples) {
    if (sample.slot === null) continue
    const key = keyOf(sample)
    members.set(key, [...members.get(key) ?? [], sample])
  }
  return [...groups].sort((a, b) => naturalCompare(a.key, b.key)).map(group => {
    const mine = members.get(group.key) ?? []
    const cells = Array.from({ length: slotCount + 1 }, (_, slot) => mine.filter(sample => sample.slot === slot))
    return { key: group.key, cells, problems: group.problems }
  })
}

const picked = (rows: GroupRow[], keys: string[]) => {
  const set = new Set(keys)
  return rows.filter(row => set.has(row.key))
}

/**
 * Picked groups (row order) that can go to training, and the rest with their reasons. A missing caption
 * alone does not block here: the launch tab decides with its「允许空描述」option.
 */
export function splitTrainable(rows: GroupRow[], keys: string[]) {
  const trainable: string[] = []
  const blocked: { key: string; problems: string[] }[] = []
  for (const row of picked(rows, keys)) {
    const problems = row.problems.filter(problem => problem !== MISSING_CAPTION)
    if (problems.length) blocked.push({ key: row.key, problems })
    else trainable.push(row.key)
  }
  return { trainable, blocked }
}

/** One line per blocked group (「组 1：缺少输出」), at most `limit` lines plus a count of the rest. */
export function blockedSummary(blocked: { key: string; problems: string[] }[], limit = 10): string {
  const lines = blocked.slice(0, limit).map(item => `组 ${item.key}：${item.problems.join('、')}`)
  if (blocked.length > limit) lines.push(`…另有 ${blocked.length - limit} 组`)
  return lines.join('\n')
}

/** Output samples of the picked groups, in row order (caption targets). */
export function outputsOf(rows: GroupRow[], keys: string[]): Sample[] {
  return picked(rows, keys).flatMap(row => row.cells[0])
}

/** Every sample of the picked groups, in row and slot order (delete targets). */
export function samplesOf(rows: GroupRow[], keys: string[]): Sample[] {
  return picked(rows, keys).flatMap(row => row.cells.flat())
}

/** Keys of the groups holding these samples, in row order. */
export function keysOfSamples(rows: GroupRow[], sampleIds: string[]): string[] {
  const ids = new Set(sampleIds)
  return rows.filter(row => row.cells.flat().some(sample => ids.has(sample.id))).map(row => row.key)
}

/** Keys of the groups left without any sample once `deletedIds` are gone. */
export function emptiedKeys(rows: GroupRow[], deletedIds: string[]): string[] {
  const gone = new Set(deletedIds)
  return rows.filter(row => row.cells.flat().every(sample => gone.has(sample.id))).map(row => row.key)
}

export type SlotOp =
  | { type: 'add'; name: string }
  | { type: 'rename'; index: number; name: string }
  | { type: 'move'; index: number; by: -1 | 1 }
  | { type: 'remove'; index: number }

/** Body items for `PUT /slots`: `from` is the slot's current 1-based index, null for a new slot. */
export function slotsUpdate(slots: string[], op: SlotOp): { from: number | null; name: string }[] {
  const items: { from: number | null; name: string }[] = slots.map((name, i) => ({ from: i + 1, name }))
  const i = 'index' in op ? op.index - 1 : -1
  if (op.type === 'add') items.push({ from: null, name: op.name })
  else if (op.type === 'rename') items[i] = { ...items[i], name: op.name }
  else if (op.type === 'remove') items.splice(i, 1)
  else {
    const j = i + op.by
    if (j >= 0 && j < items.length) [items[i], items[j]] = [items[j], items[i]]
  }
  return items
}
