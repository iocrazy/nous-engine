import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '../../api/client'
import EnvironmentPanel from './EnvironmentPanel'
import { ROOT, request, useEnvironment, useReportError, type Download } from './api'

const DOWNLOAD_STATUS: Record<string, string> = {
  queued: '排队中', downloading: '下载中', verifying: '校验中', cancelling: '正在取消',
  completed: '已下载', cancelled: '已取消', failed: '下载失败',
}
const ACTIVE_DOWNLOAD = ['queued', 'downloading', 'verifying', 'cancelling']

export default function ModelsTab({ active, envActive, onError }: { active: boolean; envActive: boolean; onError: (error: Error | null) => void }) {
  const client = useQueryClient()
  const [downloadSource, setDownloadSource] = useState('modelscope')
  const check = useEnvironment(envActive)
  const download = useQuery({
    queryKey: ['training', 'download'], enabled: active,
    queryFn: ({ signal }) => apiFetch<Download>(ROOT + '/model-download', { signal }),
    refetchInterval: active ? 2500 : false,
  })
  const downloadDone = download.data?.state === 'completed'
  useEffect(() => {
    if (downloadDone) void client.invalidateQueries({ queryKey: ['training', 'preflight'] })
  }, [client, downloadDone])

  const downloadActive = ACTIVE_DOWNLOAD.includes(download.data?.state ?? '')
  const modelDownload = useMutation({
    mutationFn: (action: 'start' | 'cancel') =>
      action === 'start'
        ? request<Download>('/model-download', 'POST', { source: downloadSource })
        : request<Download>(`/model-download/${download.data?.id}/cancel`, 'POST'),
    onSettled: () => client.invalidateQueries({ queryKey: ['training', 'download'] }),
  })
  useReportError(onError, check.error || download.error || modelDownload.error)

  return (
    <>
      <EnvironmentPanel check={check} />
      {download.data && (
        <section className="training-panel">
          <h2>模型下载</h2>
          <p>{download.data.target ?? '尚未配置模型根目录'}</p>
          <p>已准备 {(download.data.bytes / 1024 ** 3).toFixed(2)} / {(download.data.total_bytes / 1024 ** 3).toFixed(2)} GiB
            {download.data.available_bytes != null && ` · 磁盘剩余 ${(download.data.available_bytes / 1024 ** 3).toFixed(1)} GiB`}</p>
          <progress aria-label="模型下载进度" value={download.data.bytes} max={download.data.total_bytes} />
          {download.data.state && <p>{DOWNLOAD_STATUS[download.data.state] ?? download.data.state}</p>}
          {download.data.error && <p role="alert">{download.data.error}</p>}
          <div className="training-toolbar">
            <label>下载来源<select value={downloadSource} onChange={e => setDownloadSource(e.target.value)} disabled={downloadActive}>
              <option value="modelscope">ModelScope 魔搭</option>
              <option value="huggingface">Hugging Face</option>
            </select></label>
            {downloadActive
              ? <button disabled={modelDownload.isPending || download.data.state === 'cancelling'}
                  onClick={() => modelDownload.mutate('cancel')}>取消下载</button>
              : <button disabled={!download.data.target || Boolean(check.data?.model_path) || modelDownload.isPending}
                  onClick={() => modelDownload.mutate('start')}>下载或补齐组件</button>}
          </div>
        </section>
      )}
    </>
  )
}
