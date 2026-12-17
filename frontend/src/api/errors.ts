export class NousApiError extends Error {
  type: string
  code?: string
  param?: string
  requestId?: string
  httpStatus: number
  /** The parsed JSON error body as received; some routes carry structured `detail` objects. */
  body: unknown

  constructor(payload: any, httpStatus: number, fallbackRequestId?: string) {
    const err = payload?.error ?? {}
    super(err.message ?? (typeof payload?.detail?.message === 'string' ? payload.detail.message : `HTTP ${httpStatus}`))
    this.name = 'NousApiError'
    this.type = err.type ?? 'api_error'
    this.code = err.code
    this.param = err.param
    this.requestId = err.request_id ?? fallbackRequestId
    this.httpStatus = httpStatus
    this.body = payload
  }
}
