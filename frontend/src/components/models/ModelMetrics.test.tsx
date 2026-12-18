import { expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { ModelMetricsView } from './ModelMetrics'

it('distinguishes idle, missing and inapplicable metrics on cards', () => {
  const { rerender } = render(<ModelMetricsView card metrics={{ running: 0, limit: 8, kv_tokens: 138922, kv_fraction: 0 }} />)
  expect(screen.getByText('0 / 8')).toBeVisible()
  expect(screen.getByText('138,922 · 0%')).toBeVisible()
  rerender(<ModelMetricsView card metrics={{ limit: 1, kv_applicable: false }} />)
  expect(screen.getByText('不适用')).toBeVisible()
  expect(screen.getByText('上限 1')).toBeVisible()
  rerender(<ModelMetricsView card metrics={{ running: 2, limit: 8, vram_mib: null }} />)
  expect(screen.getByText('未提供')).toBeVisible()
  expect(screen.queryByText(/GiB/)).toBeNull()
})
