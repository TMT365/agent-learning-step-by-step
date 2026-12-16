/** Agent 事件流里的一帧 `event` 负载，对应 src/web/app.py 的 SSE 序列化。 */
export interface AgentEvent {
  type: string
  text: string
  stream_id?: string | null
  final?: boolean
  meta?: Record<string, unknown> | null
}

/** 后端 `/api/sessions/{id}/messages` 通过 SSE 推送的每一帧。 */
export type StreamFrame =
  | { type: 'event'; event: AgentEvent }
  | { type: 'done'; answer?: string }
  | { type: 'error'; message?: string }
  | { type: 'canceled' }

export type TurnStatus = 'streaming' | 'done' | 'error' | 'canceled'

export interface ThoughtBlock {
  kind: 'thought'
  id: string
  streamId: string
  text: string
  done: boolean
}

export interface ActionBlock {
  kind: 'action'
  id: string
  streamId: string
  text: string
  done: boolean
}

export interface ToolBlock {
  kind: 'tool'
  id: string
  streamId: string
  name: string
  arguments: unknown
  state: 'running' | 'ok' | 'error'
  output: string
  durationMs: number | null
  errorKind: string | null
  showDetail: boolean
}

export interface NoteBlock {
  kind: 'note'
  id: string
  tone: 'notice' | 'error'
  title: string
  text: string
}

export type ProcessBlock = ThoughtBlock | ActionBlock | ToolBlock | NoteBlock

export interface AnswerStream {
  text: string
  done: boolean
}

/** 一次问答：用户的问题 + Agent 的执行过程 + 最终回答。 */
export interface ChatTurn {
  id: string
  question: string
  createdAt: number
  status: TurnStatus
  processBlocks: ProcessBlock[]
  processOpen: boolean
  statusLine: string
  answers: Record<string, AnswerStream>
  finalAnswer: string
  error: string
  /** 执行过程中最近一次 `event: error` 的原文；若最终 done 没有回答，用它作为本轮错误。 */
  lastError: string
}

export interface ChatSession {
  id: string
  title: string
  createdAt: number
  updatedAt: number
  streaming: boolean
  turns: ChatTurn[]
}

export interface HealthResponse {
  status: string
  active_sessions: number
}

export type Suggestion = {
  id: string
  label: string
  prompt: string
}
