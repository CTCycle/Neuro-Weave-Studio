// Copyright © 2026 Thomas Virdis
// Licensed under the MIT License.

import { ApiError } from '../../core/api/api-error'
import type { JobResponse } from '../../domain/types'

export const terminalJobStates = new Set<JobResponse['state']>(['succeeded', 'terminated', 'failed'])

const MAX_CONSECUTIVE_POLL_FAILURES = 5

export interface JobPollingOptions {
  intervalMs: number
  timeoutMs: number
  isDestroyed?: () => boolean
}

/**
 * Poll a submitted job until the server reports a terminal state or the
 * bounded wait expires. The caller remains responsible for presenting a
 * timeout as an in-progress/unknown result rather than as a worker failure.
 * A dropped status request says nothing about the job, so brief connection
 * failures are retried; API errors and repeated failures are rethrown.
 */
export async function pollJobUntilTerminal(
  initial: JobResponse,
  getJob: (jobId: string) => Promise<JobResponse>,
  onUpdate: (job: JobResponse) => void,
  options: JobPollingOptions,
): Promise<JobResponse> {
  let current = initial
  let failures = 0
  const deadline = Date.now() + options.timeoutMs
  while (!terminalJobStates.has(current.state)) {
    if (options.isDestroyed?.()) return current
    const remaining = deadline - Date.now()
    if (remaining <= 0) return current
    await delay(Math.min(options.intervalMs, remaining))
    if (options.isDestroyed?.()) return current
    try {
      current = await getJob(current.id)
    } catch (reason) {
      failures += 1
      const connectionLost = reason instanceof ApiError && reason.status === 0
      if (!connectionLost || failures >= MAX_CONSECUTIVE_POLL_FAILURES) throw reason
      continue
    }
    failures = 0
    onUpdate(current)
  }
  return current
}

function delay(durationMs: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, durationMs))
}
