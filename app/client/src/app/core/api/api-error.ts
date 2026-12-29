// Copyright © 2026 Thomas Virdis
// Licensed under the MIT License.

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
    public readonly detail: unknown = null,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

export function apiErrorMessage(detail: unknown, fallback: string): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) return requestErrorMessage(detail) || fallback
  if (typeof detail !== 'object' || detail === null) return fallback

  const payload = detail as Record<string, unknown>
  const message = typeof payload['message'] === 'string' ? payload['message'] : null
  const diagnostics = diagnosticMessages(payload['diagnostics'])
  if (message && diagnostics.length) return `${message} (${diagnostics.join(' ')})`
  if (message) return message
  if (diagnostics.length) return diagnostics.join(' ')
  return fallback
}

const MAX_REQUEST_ERRORS = 3

/** Summarize FastAPI request validation errors, naming the field each one refers to. */
function requestErrorMessage(errors: unknown[]): string {
  const messages = errors.flatMap((error) => {
    const { loc, msg } = (error ?? {}) as { loc?: unknown; msg?: unknown }
    if (typeof msg !== 'string') return []
    const field = Array.isArray(loc) ? loc.slice(1).join('.') : ''
    const text = msg.replace(/^Value error, /, '')
    return [field ? `${field}: ${text}` : text]
  })
  const hidden = messages.length - MAX_REQUEST_ERRORS
  return messages.slice(0, MAX_REQUEST_ERRORS).join('; ') + (hidden > 0 ? `; and ${hidden} more` : '')
}

function diagnosticMessages(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value
    .map((item) => typeof item === 'object' && item !== null && 'message' in item ? (item as { message?: unknown }).message : null)
    .filter((message): message is string => typeof message === 'string' && message.length > 0)
}
