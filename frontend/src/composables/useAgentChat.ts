import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import {
  ApiError,
  checkHealth,
  createSession as apiCreateSession,
  deleteSession as apiDeleteSession,
  streamMessage,
} from '../api'
import { applyFrame, createSessionRecord, createTurn } from '../chat'
import type { ChatSession, ChatTurn } from '../types'

export const MAX_CONTENT = 8000

export type HealthState = 'checking' | 'online' | 'offline'

export function friendlyError(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 0) return error.message || '无法连接后端服务，请确认服务已启动。'
    if (error.status === 404) return '会话不存在或已过期，请新建对话。'
    if (error.status === 409) return '上一条消息仍在处理中，请稍候再试。'
    if (error.status === 503) return error.message || 'Agent 会话暂时不可用，请稍后重试。'
    return error.message || '请求失败，请稍后重试。'
  }
  if (error instanceof Error && error.message) return error.message
  return '发生了未知错误，请稍后重试。'
}

export function useAgentChat() {
  const sessions = ref<ChatSession[]>([])
  const activeId = ref<string | null>(null)
  const activeSession = computed<ChatSession | null>(
    () => sessions.value.find((session) => session.id === activeId.value) ?? null,
  )
  const draft = ref('')
  /** 正在创建会话 / 投递消息的短暂阶段（不含流式等待）。 */
  const sending = ref(false)
  const health = ref<HealthState>('checking')

  let healthTimer: number | null = null
  let healthController: AbortController | null = null

  async function refreshHealth(options: { silent?: boolean } = {}): Promise<void> {
    if (!options.silent) health.value = 'checking'
    healthController?.abort()
    const controller = new AbortController()
    healthController = controller
    const timeout = window.setTimeout(() => controller.abort(), 5000)
    try {
      const result = await checkHealth(controller.signal)
      if (healthController === controller && result.status === 'ok') health.value = 'online'
    } catch {
      if (healthController === controller) health.value = 'offline'
    } finally {
      window.clearTimeout(timeout)
    }
  }

  onMounted(() => {
    void refreshHealth()
    healthTimer = window.setInterval(() => void refreshHealth({ silent: true }), 15000)
  })

  onBeforeUnmount(() => {
    if (healthTimer !== null) window.clearInterval(healthTimer)
    healthController?.abort()
  })

  /** 开始一段新对话：不立刻请求后端，等第一条消息发送时再懒创建会话。 */
  function newChat(): void {
    activeId.value = null
  }

  async function streamTurn(session: ChatSession, turn: ChatTurn, text: string): Promise<void> {
    try {
      await streamMessage(session.id, text, (frame) => applyFrame(turn, frame))
      health.value = 'online'
      if (turn.status === 'streaming') {
        turn.status = 'error'
        turn.error = '流式连接意外结束，本轮回答可能不完整，请重试。'
      }
    } catch (error) {
      const message = friendlyError(error)
      if (turn.status === 'streaming') {
        turn.status = 'error'
        turn.error = message
      }
      if (error instanceof ApiError && error.status === 0) health.value = 'offline'
    } finally {
      session.streaming = false
      session.updatedAt = Date.now()
    }
  }

  /**
   * 发送一条问题。raw 为空时取输入框内容（发送后清空），
   * raw 非空时作为推荐问题直接发送，不打断用户正在写的草稿。
   */
  async function sendQuestion(raw?: string): Promise<void> {
    if (sending.value) return
    const typed = raw === undefined
    const text = (typed ? draft.value : raw).trim()
    if (!text) return
    if (Array.from(text).length > MAX_CONTENT) {
      ElMessage.warning(`问题有点长，请控制在 ${MAX_CONTENT} 字以内。`)
      return
    }
    if (activeSession.value?.streaming) {
      ElMessage.info('上一条回答还在生成中，请稍候。')
      return
    }

    sending.value = true
    try {
      let target = activeSession.value
      if (!target) {
        const id = await apiCreateSession()
        const created = createSessionRecord(id, text)
        sessions.value.unshift(created)
        activeId.value = id
        // 从 ref 里取回的是响应式代理，后续对它和它内部 turn 的修改才会触发视图更新。
        target = sessions.value.find((session) => session.id === id) ?? created
        health.value = 'online'
      }

      if (typed) draft.value = ''

      target.turns.push(createTurn(text))
      const turn = target.turns[target.turns.length - 1] as ChatTurn
      target.streaming = true
      target.updatedAt = Date.now()
      void streamTurn(target, turn, text)
    } catch (error) {
      if (error instanceof ApiError && error.status === 0) health.value = 'offline'
      ElMessage.error(`暂时无法发送：${friendlyError(error)}`)
    } finally {
      sending.value = false
    }
  }

  async function removeSession(id: string): Promise<boolean> {
    const index = sessions.value.findIndex((session) => session.id === id)
    if (index === -1) return false
    try {
      await apiDeleteSession(id)
    } catch (error) {
      if (error instanceof ApiError && error.status === 0) health.value = 'offline'
      ElMessage.error(`删除失败：${friendlyError(error)}`)
      return false
    }

    const currentIndex = sessions.value.findIndex((session) => session.id === id)
    if (currentIndex === -1) return true
    sessions.value.splice(currentIndex, 1)
    if (activeId.value === id) {
      const next =
        sessions.value[Math.min(currentIndex, sessions.value.length - 1)] ??
        sessions.value[sessions.value.length - 1] ??
        null
      activeId.value = next ? next.id : null
    }
    ElMessage.success('对话已删除')
    return true
  }

  return {
    sessions,
    activeId,
    activeSession,
    draft,
    sending,
    health,
    refreshHealth,
    newChat,
    sendQuestion,
    removeSession,
  }
}
