import { useQuery } from '@tanstack/react-query'
import { apiFetch } from './client'

export interface ModelMetrics {
  vram_mib?: number | null
  running?: number
  waiting?: number
  limit?: number
  context?: number
  kv_applicable?: boolean
  kv_tokens?: number
  kv_fraction?: number
}

export function useModelMetrics(enabled: boolean) {
  const query = useQuery({
    queryKey: ['observability', 'models'],
    queryFn: ({ signal }) => apiFetch<Record<string, ModelMetrics>>('/api/v1/observability/models', { signal }),
    enabled,
    staleTime: 2500,
    refetchInterval: 5000,
    retry: false,
  })
  return query.isError ? undefined : query.data
}
