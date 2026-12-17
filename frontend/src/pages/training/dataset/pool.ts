/**
 * Run `worker` over `items` with at most `limit` in flight. A worker that throws does not stop the rest;
 * once `signal` aborts no new item is started (in-flight ones are left to finish).
 */
export async function runPool<T>(
  items: T[], limit: number, worker: (item: T) => Promise<void>, signal?: AbortSignal,
): Promise<void> {
  let next = 0
  const lane = async () => {
    while (!signal?.aborted && next < items.length) {
      const item = items[next++]
      try {
        await worker(item)
      } catch {
        // one failing item must not stop the others; callers record failures in `worker`
      }
    }
  }
  const width = Math.max(1, Math.min(Math.floor(limit) || 1, items.length))
  await Promise.all(Array.from({ length: width }, lane))
}
