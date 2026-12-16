import type { HealthResponse, StreamFrame } from './types'

/** API 层抛出的带 HTTP 状态码的错误；status=0 表示网络层失败。 */
export class ApiError extends Error {
  status: number

  constructor(message: string, status = 0) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function readErrorDetail(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as {
      detail?: unknown
      message?: unknown
    }
    if (typeof data.detail === 'string' && data.detail.trim()) {
      return data.detail.trim()
    }
    if (Array.isArray(data.detail)) {
      // FastAPI 的 422 校验错误：detail 是 [{ msg, loc, ... }]
      const messages = data.detail
        .map((item) =>
          item && typeof item === 'object' && 'msg' in item
            ? String((item as { msg: unknown }).msg)
            : '',
        )
        .filter(Boolean)
      if (messages.length) return messages.join('；')
    }
    if (typeof data.message === 'string' && data.message.trim()) {
      return data.message.trim()
    }
  } catch {
    // 响应体不是 JSON，退回状态码描述。
  }
  return `请求失败（HTTP ${response.status}）`
}

async function request(input: string, init?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(input, init)
  } catch {
    throw new ApiError('无法连接后端服务，请确认服务已启动。', 0)
  }
  if (!response.ok) {
    throw new ApiError(await readErrorDetail(response), response.status)
  }
  return response
}

export async function checkHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await request('/api/health', {
    method: 'GET',
    headers: { Accept: 'application/json' },
    cache: 'no-store',
    signal,
  })
  return (await response.json()) as HealthResponse
}

export async function createSession(): Promise<string> {
  const response = await request('/api/sessions', {
    method: 'POST',
    headers: { Accept: 'application/json' },
  })
  const payload = (await response.json()) as { id?: unknown }
  if (typeof payload.id !== 'string' || !payload.id) {
    throw new ApiError('服务端没有返回有效的会话 id。', 0)
  }
  return payload.id
}

export async function deleteSession(id: string): Promise<void> {
  const response = await fetch(`/api/sessions/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  })
  if (response.ok || response.status === 404) return
  throw new ApiError(await readErrorDetail(response), response.status)
}

function isStreamFrame(value: unknown): value is StreamFrame {
  if (!value || typeof value !== 'object') return false
  const type = (value as { type?: unknown }).type
  return type === 'event' || type === 'done' || type === 'error' || type === 'canceled'
}

/** 解析一个完整的 SSE 事件块（以空行分隔），忽略 `:` 注释心跳。 */
function consumeSseBlock(block: string, onFrame: (frame: StreamFrame) => void): void {
  const dataLines: string[] = []
  for (const line of block.split(/\r?\n/)) {
    if (!line || line.startsWith(':')) continue
    if (!line.startsWith('data:')) continue
    let value = line.slice(5)
    if (value.startsWith(' ')) value = value.slice(1)
    dataLines.push(value)
  }
  if (!dataLines.length) return

  let parsed: unknown
  try {
    parsed = JSON.parse(dataLines.join('\n'))
  } catch {
    return
  }
  if (isStreamFrame(parsed)) onFrame(parsed)
}

/**
 * 发送一条消息并读取 SSE 流，每解析出一帧调用一次 onFrame。
 * HTTP 层错误以 ApiError 抛出；流中途断开则以 ApiError(status=0) 抛出。
 */
export async function streamMessage(
  sessionId: string,
  content: string,
  onFrame: (frame: StreamFrame) => void,
): Promise<void> {
  const response = await request(`/api/sessions/${encodeURIComponent(sessionId)}/messages`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify({ content }),
  })
  if (!response.body) {
    throw new ApiError('当前浏览器不支持流式响应（ReadableStream）。', 0)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split(/\r?\n\r?\n/)
      buffer = blocks.pop() ?? ''
      for (const block of blocks) consumeSseBlock(block, onFrame)
    }
    buffer += decoder.decode()
    if (buffer.trim()) consumeSseBlock(buffer, onFrame)
  } catch {
    throw new ApiError('与后端的连接中断，回答可能不完整。', 0)
  } finally {
    try {
      reader.releaseLock()
    } catch {
      // 已释放或已关闭，忽略。
    }
  }
}
