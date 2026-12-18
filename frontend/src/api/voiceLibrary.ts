import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from './client'

// 音色库(后端 routes/voice_library.py):一个音色 = 名字 + 1–4 段参考音,每段带逐字稿。
export interface VoiceClip {
  id: string
  text: string
  mime: string
  size_bytes: number
  /** 只有 WAV 算得出时长,其余格式为 null。 */
  seconds: number | null
}

export interface LibraryVoice {
  id: string
  name: string
  description: string
  tags: string[]
  clips: VoiceClip[]
}

export const MAX_CLIPS_PER_VOICE = 4
const KEY = ['voice-library']
const BASE = '/api/v1/voice-library'

export function clipAudioUrl(voiceId: string, clipId: string) {
  return `${BASE}/${voiceId}/clips/${clipId}/audio`
}

export function useVoiceLibrary() {
  return useQuery({ queryKey: KEY, queryFn: () => apiFetch<LibraryVoice[]>(BASE), staleTime: 30_000 })
}

/** 引擎里没加载模型时,语音请求还能不能交给 ComfyUI(模型名 → 那边装了它的节点且连得上)。 */
export function useTtsComfyHosting() {
  return useQuery({
    queryKey: ['tts-backends'],
    queryFn: () => apiFetch<{ comfyui: Record<string, boolean> }>('/api/v1/tts-all-in-one/backends'),
    select: d => d.comfyui,
    staleTime: 30_000,
    retry: false,
  })
}

/** 往音色里存一段参考音;`voiceId` 不给就先用 `name` 新建音色。 */
export function useSaveClip() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (v: { voiceId?: string; name?: string; file: File; text: string }) => {
      let voiceId = v.voiceId
      let created = false
      if (!voiceId) {
        voiceId = (await apiFetch<LibraryVoice>(BASE, {
          method: 'POST', body: JSON.stringify({ name: v.name ?? '' }),
        })).id
        created = true
      }
      const form = new FormData()
      form.append('file', v.file)
      form.append('text', v.text)
      try {
        return await apiFetch<VoiceClip>(`${BASE}/${voiceId}/clips`, { method: 'POST', body: form })
      } catch (e) {
        // 片段没存进去就别留一个空音色(空音色选了也用不了)。
        if (created) await apiFetch(`${BASE}/${voiceId}`, { method: 'DELETE' }).catch(() => undefined)
        throw e
      }
    },
    onSettled: () => qc.invalidateQueries({ queryKey: KEY }),
  })
}

export function useDeleteVoice() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (voiceId: string) => apiFetch(`${BASE}/${voiceId}`, { method: 'DELETE' }),
    onSettled: () => qc.invalidateQueries({ queryKey: KEY }),
  })
}

export function useDeleteClip() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (v: { voiceId: string; clipId: string }) =>
      apiFetch(`${BASE}/${v.voiceId}/clips/${v.clipId}`, { method: 'DELETE' }),
    onSettled: () => qc.invalidateQueries({ queryKey: KEY }),
  })
}
