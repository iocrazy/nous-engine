import { describe, expect, it } from 'vitest'
import { configRefetchMs } from './api'

const missing = { spec: {}, arguments: null }
const present = { spec: {}, arguments: { lr: 1e-4 } }

describe('configRefetchMs', () => {
  it('polls an active training run until the trainer arguments appear', () => {
    expect(configRefetchMs({ kind: 'training', status: 'running' }, missing)).toBe(5000)
    expect(configRefetchMs({ kind: 'training', status: 'preparing' }, undefined)).toBe(5000)
    expect(configRefetchMs({ kind: 'training', status: 'running' }, present)).toBe(false)
  })

  it('stops once the run is no longer active', () => {
    expect(configRefetchMs({ kind: 'training', status: 'completed' }, missing)).toBe(false)
    expect(configRefetchMs({ kind: 'training', status: 'failed' }, undefined)).toBe(false)
  })

  it('never polls for runs that are not trainings', () => {
    expect(configRefetchMs({ kind: 'preview', status: 'running' }, missing)).toBe(false)
    expect(configRefetchMs({ kind: 'test', status: 'running' }, missing)).toBe(false)
  })
})
