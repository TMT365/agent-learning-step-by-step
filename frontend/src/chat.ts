import type {
  ActionBlock,
  AnswerStream,
  ChatSession,
  ChatTurn,
  StreamFrame,
  ThoughtBlock,
  ToolBlock,
} from './types'

let seq = 0

function nextId(prefix: string): string {
  seq += 1
  return `${prefix}-${Date.now().toString(36)}-${seq}`
}

export function createTurn(question: string): ChatTurn {
  return {
    id: nextId('turn'),
    question,
    createdAt: Date.now(),
    status: 'streaming',
    processBlocks: [],
    processOpen: true,
    statusLine: '',
    answers: {},
    finalAnswer: '',
    error: '',
    lastError: '',
  }
}

export function createSessionRecord(id: string, firstQuestion: string): ChatSession {
  const now = Date.now()
  return {
    id,
    title: deriveTitle(firstQuestion),
    createdAt: now,
    updatedAt: now,
    streaming: false,
    turns: [],
  }
}

export function deriveTitle(question: string, maxLength = 24): string {
  const clean = question.replace(/\s+/g, ' ').trim()
  const chars = Array.from(clean)
  if (chars.length <= maxLength) return clean
  return `${chars.slice(0, maxLength).join('')}…`
}

function findThought(turn: ChatTurn, streamId: string): ThoughtBlock | undefined {
  return turn.processBlocks.find(
    (block): block is ThoughtBlock => block.kind === 'thought' && block.streamId === streamId,
  )
}

function findAction(turn: ChatTurn, streamId: string): ActionBlock | undefined {
  return turn.processBlocks.find(
    (block): block is ActionBlock => block.kind === 'action' && block.streamId === streamId,
  )
}

function findTool(turn: ChatTurn, streamId: string): ToolBlock | undefined {
  return turn.processBlocks.find(
    (block): block is ToolBlock => block.kind === 'tool' && block.streamId === streamId,
  )
}

function metaString(meta: Record<string, unknown> | null | undefined, key: string): string {
  const value = meta?.[key]
  return typeof value === 'string' ? value : ''
}

function pushNote(turn: ChatTurn, tone: 'notice' | 'error', title: string, text: string): void {
  turn.processBlocks.push({
    kind: 'note',
    id: nextId('note'),
    tone,
    title,
    text,
  })
}

/** 收尾时封口未完成的思考/行动，并把仍停在“调用中”的工具标为失败，避免终态后还显示加载动画。 */
function finalizeOpenBlocks(turn: ChatTurn): void {
  for (const block of turn.processBlocks) {
    if (block.kind === 'thought' || block.kind === 'action') {
      block.done = true
    } else if (block.kind === 'tool' && block.state === 'running') {
      block.state = 'error'
      block.errorKind = block.errorKind ?? 'canceled'
    }
  }
}

/**
 * 把一帧 SSE 负载应用到一次问答上（纯状态归约，便于单测与排查）。
 * 约定：thought/action/answer 的 final=true 帧携带完整段落文本，需要整体替换；
 * 其它增量帧按 stream_id 追加；stream_reset 清掉对应 stream 的临时内容。
 */
export function applyFrame(turn: ChatTurn, frame: StreamFrame): void {
  if (frame.type === 'done') {
    turn.finalAnswer = typeof frame.answer === 'string' ? frame.answer : ''
    for (const answer of Object.values(turn.answers)) answer.done = true
    finalizeOpenBlocks(turn)
    if (turn.finalAnswer.trim()) {
      turn.status = 'done'
      // 回答已经完成：把执行过程折叠起来，让最终答案成为视觉重点；用户可随时展开。
      if (turn.processBlocks.length) turn.processOpen = false
    } else if (turn.lastError) {
      // 后端在反复重试失败后仍可能以 done + 空 answer 收尾；
      // 这时应显示为未完成，并把真正的原因提到最显眼的位置。
      turn.status = 'error'
      turn.error = summarizeRunError(turn.lastError)
      turn.processOpen = false
    } else {
      turn.status = 'done'
      if (turn.processBlocks.length) turn.processOpen = false
    }
    return
  }

  if (frame.type === 'error') {
    turn.status = 'error'
    turn.error = typeof frame.message === 'string' && frame.message ? frame.message : 'Agent 运行失败。'
    finalizeOpenBlocks(turn)
    turn.processOpen = false
    return
  }

  if (frame.type === 'canceled') {
    turn.status = 'canceled'
    turn.error = '本次回答已取消。'
    finalizeOpenBlocks(turn)
    turn.processOpen = false
    return
  }

  // 终态之后迟到的 event 帧不应覆盖已经落定的回答。
  if (turn.status !== 'streaming') return

  const event = frame.event
  const text = typeof event.text === 'string' ? event.text : ''
  const meta = event.meta

  switch (event.type) {
    case 'thought': {
      const streamId = event.stream_id || 'thought'
      let block = findThought(turn, streamId)
      if (!block) {
        block = { kind: 'thought', id: streamId, streamId, text: '', done: false }
        turn.processBlocks.push(block)
      }
      block.text = event.final ? text : block.text + text
      block.done = Boolean(event.final)
      break
    }

    case 'action': {
      const streamId = event.stream_id || 'action'
      let block = findAction(turn, streamId)
      if (!block) {
        block = { kind: 'action', id: streamId, streamId, text: '', done: false }
        turn.processBlocks.push(block)
      }
      block.text = event.final ? text : block.text + text
      block.done = Boolean(event.final)
      break
    }

    case 'answer': {
      const streamId = event.stream_id || 'answer'
      const previous: AnswerStream | undefined = turn.answers[streamId]
      const next: AnswerStream = {
        text: event.final ? text : (previous?.text ?? '') + text,
        done: Boolean(event.final),
      }
      turn.answers[streamId] = next
      break
    }

    case 'stream_reset': {
      const streamId = event.stream_id
      if (!streamId) break
      delete turn.answers[streamId]
      turn.processBlocks = turn.processBlocks.filter((block) => {
        if (block.kind === 'thought' || block.kind === 'action' || block.kind === 'tool') {
          return block.streamId !== streamId
        }
        return true
      })
      break
    }

    case 'tool_call': {
      const name = metaString(meta, 'tool_name') || 'tool'
      const streamId =
        event.stream_id ||
        `tool:${name}:${turn.processBlocks.filter((block) => block.kind === 'tool').length}`
      let block = findTool(turn, streamId)
      if (!block) {
        block = {
          kind: 'tool',
          id: streamId,
          streamId,
          name,
          arguments: meta?.arguments ?? '',
          state: 'running',
          output: '',
          durationMs: null,
          errorKind: null,
          showDetail: true,
        }
        turn.processBlocks.push(block)
      } else {
        block.arguments = meta?.arguments ?? block.arguments
      }
      if (metaString(meta, 'tool_name')) block.name = metaString(meta, 'tool_name')
      block.state = 'running'
      break
    }

    case 'tool_result': {
      const name = metaString(meta, 'tool_name') || 'tool'
      const streamId = event.stream_id || `tool:${name}:result`
      let block = findTool(turn, streamId)
      if (!block) {
        block = {
          kind: 'tool',
          id: streamId,
          streamId,
          name,
          arguments: '',
          state: 'running',
          output: '',
          durationMs: null,
          errorKind: null,
          showDetail: true,
        }
        turn.processBlocks.push(block)
      }
      block.output = text
      block.state = meta?.ok === false ? 'error' : 'ok'
      const duration = meta?.duration_ms
      block.durationMs = typeof duration === 'number' && Number.isFinite(duration) ? duration : null
      const errorKind = meta?.error_kind
      block.errorKind = typeof errorKind === 'string' ? errorKind : null
      break
    }

    case 'error': {
      const message = text || '运行过程中出现错误。'
      turn.lastError = message
      pushNote(turn, 'error', '运行提示', message)
      break
    }

    case 'notice': {
      pushNote(turn, 'notice', metaString(meta, 'title') || '流程提示', text)
      break
    }

    case 'status': {
      turn.statusLine = text
      break
    }

    default:
      // user_input 已由本地问题气泡展示；未知事件保持前向兼容，直接忽略。
      break
  }
}

/** 已到达的回答文本；终态以 done 帧里的 answer 为准。 */
export function answerTextOf(turn: ChatTurn): string {
  const final = turn.finalAnswer.trim()
  if (final) return final
  return Object.values(turn.answers)
    .map((stream) => stream.text)
    .filter((text) => text.trim())
    .join('\n\n')
    .trim()
}

export function thoughtCharCount(turn: ChatTurn): number {
  return turn.processBlocks.reduce((total, block) => {
    if (block.kind === 'thought') return total + Array.from(block.text.trim()).length
    return total
  }, 0)
}

export function toolCount(turn: ChatTurn): number {
  return turn.processBlocks.filter((block) => block.kind === 'tool').length
}

export function noteCount(turn: ChatTurn): number {
  return turn.processBlocks.filter((block) => block.kind === 'note').length
}

/**
 * 把后端原样透传的 provider 报错整理成适合直接展示的一句话。
 * 例如 `调用LLM API失败... {'error': {'message': '已达到 Token Plan 用量上限...'}}`
 * 只提取最内层的 message；拿不到时原样返回，绝不隐藏原始信息。
 */
export function summarizeRunError(raw: string): string {
  const text = raw.trim()
  if (!text) return ''
  const singleQuoted = text.match(/'message':\s*'([^']+)'/)
  if (singleQuoted?.[1]) return singleQuoted[1].trim()
  const doubleQuoted = text.match(/"message":\s*"([^"]+)"/)
  if (doubleQuoted?.[1]) return doubleQuoted[1].trim()
  return text
}

export function prettyValue(value: unknown): string {
  if (value === null || value === undefined) return '（无）'
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed) return '（空）'
    if (
      (trimmed.startsWith('{') && trimmed.endsWith('}')) ||
      (trimmed.startsWith('[') && trimmed.endsWith(']'))
    ) {
      try {
        return JSON.stringify(JSON.parse(trimmed), null, 2)
      } catch {
        return value
      }
    }
    return value
  }
  try {
    return JSON.stringify(value, null, 2) ?? String(value)
  } catch {
    return String(value)
  }
}

export function formatDuration(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`
  return `${Math.round(ms)} ms`
}
