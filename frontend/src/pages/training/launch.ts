import { errorDetail } from './dataset/batch'
import { MISSING_CAPTION, type GroupRow } from './dataset/groups'

export type LaunchParams = {
  epochs: number; repeat: number; rank: number; learning_rate: number; max_pixels: number; save_steps: number
}
export type GroupIssue = { key: string; problems: string[] }

/** `POST /runs` body: plain datasets send sample ids, edit datasets group keys (never both). */
export function runBody(edit: boolean, params: LaunchParams, name: string, datasetId: string, picked: string[],
  allowBlank: boolean) {
  return edit
    ? { ...params, name, dataset_id: datasetId, group_keys: picked, allow_blank: allowBlank }
    : { ...params, name, dataset_id: datasetId, sample_ids: picked, allow_blank: allowBlank }
}

/**
 * Picked groups (picked order) the server would refuse with this 允许空描述 choice — same rule as
 * `training_groups.trainable`; a key the dataset no longer has gets the server's「样本组不存在」.
 */
export function launchBlocked(rows: GroupRow[], keys: string[], allowBlank: boolean): GroupIssue[] {
  const byKey = new Map(rows.map(row => [row.key, row]))
  const blocked: GroupIssue[] = []
  for (const key of keys) {
    const row = byKey.get(key)
    const problems = row
      ? row.problems.filter(problem => !(allowBlank && problem === MISSING_CAPTION))
      : ['样本组不存在']
    if (problems.length) blocked.push({ key, problems })
  }
  return blocked
}

/** Why 开始训练 is disabled, or '' when it is not. */
export function launchDisabledReason({ canQueue, loading, count, name, edit, blocked }: {
  /** A dataset is selected but its detail (mode, groups) has not arrived yet. */
  canQueue: boolean; loading: boolean; count: number; name: string; edit: boolean; blocked: GroupIssue[]
}): string {
  if (!canQueue) return '训练环境未就绪，见上方检查'
  if (loading) return '数据集加载中'
  if (!count) return edit ? '先在数据集页选择组' : '先在数据集页选择素材'
  if (!name.trim()) return '填写任务名称'
  if (!blocked.length) return ''
  return blocked.every(item => item.problems.every(problem => problem === MISSING_CAPTION))
    ? `${blocked.length} 组缺少描述：勾选「允许空描述」或先补描述`
    : `${blocked.length} 组不能训练，见下方标记`
}

/** The per-group reasons of a 422 `untrainable_groups` answer; [] for any other error. */
export function rejectedGroups(error: unknown): GroupIssue[] {
  const groups = errorDetail(error).groups
  return Array.isArray(groups) ? groups : []
}
