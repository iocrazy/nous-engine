/**
 * Input images of an edit preview: a group of the training snapshot or an uploaded set (`inputs_token`),
 * never both. The state names the run it was chosen for, so switching runs drops it.
 */
export type PreviewInputState = { runId: string; group: string; token: string; files: string[]; error: string }

export const emptyInput = (runId: string): PreviewInputState => ({ runId, group: '', token: '', files: [], error: '' })

export const withGroup = (runId: string, group: string): PreviewInputState => ({ ...emptyInput(runId), group })

/** A new upload replaces the previous token and clears the chosen group. */
export const withUpload = (runId: string, token: string, files: string[]): PreviewInputState =>
  ({ ...emptyInput(runId), token, files })

/** A failed upload leaves no source chosen, so the comparison cannot go out with an older set by mistake. */
export const withUploadError = (runId: string, error: string): PreviewInputState => ({ ...emptyInput(runId), error })

/** The state for `runId`: unchanged (same object) if it was chosen for that run, otherwise empty. */
export function syncInput(state: PreviewInputState, runId: string): PreviewInputState {
  return state.runId === runId ? state : emptyInput(runId)
}

export function uploadCountError(count: number): string {
  return count >= 1 && count <= 4 ? '' : '请选择 1–4 张输入图'
}

/** `POST /runs/{id}/preview` body; plain runs send the base fields only, as before. */
export function previewBody<T extends object>(base: T, edit: boolean, input: PreviewInputState) {
  return edit ? { ...base, group: input.group || null, inputs_token: input.token || null } : base
}

/** Why 生成对比 is disabled (besides a pending request), or '' when it is not. */
export function previewBlockReason({ edit, input, prompt, uploading }: {
  edit: boolean; input: PreviewInputState; prompt: string; uploading: boolean
}): string {
  if (!prompt.trim()) return '填写对比提示词'
  if (!edit) return ''
  if (uploading) return '正在上传输入图'
  return input.group || input.token ? '' : '先选择样本组或上传输入图'
}
