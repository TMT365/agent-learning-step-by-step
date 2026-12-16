<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import type { InputInstance } from 'element-plus'
import {
  ArrowRight,
  Check,
  Close,
  CopyDocument,
  Delete,
  InfoFilled,
  Menu,
  Plus,
  Promotion,
  Refresh,
  Tools,
  TopRight,
  WarningFilled,
} from '@element-plus/icons-vue'
import {
  answerTextOf,
  formatDuration,
  noteCount,
  prettyValue,
  thoughtCharCount,
  toolCount,
} from './chat'
import { MAX_CONTENT, useAgentChat } from './composables/useAgentChat'
import type { ChatSession, ChatTurn, Suggestion, ToolBlock } from './types'

const {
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
} = useAgentChat()

const SUGGESTIONS: Suggestion[] = [
  { id: 'weather', label: '查天气', prompt: '杭州现在天气怎么样？适合出门吗？' },
  { id: 'geo', label: '知地理', prompt: '帮我查一下京都的经纬度。' },
  { id: 'search', label: '搜近况', prompt: '最近有什么值得关注的开源大模型发布？' },
  { id: 'reason', label: '纯推理', prompt: '用三句话解释什么是 ReAct Agent。' },
]

const mobileSidebarOpen = ref(false)
const chatScroll = ref<HTMLElement | null>(null)
const inputRef = ref<InputInstance | null>(null)
const stickToBottom = ref(true)
const copiedTurnId = ref('')
let scrollFrame: number | null = null
let copiedTimer: number | null = null

const activeTitle = computed(() => activeSession.value?.title ?? '新对话')
const activeTurnsLabel = computed(() => {
  const count = activeSession.value?.turns.length ?? 0
  return count > 0 ? `${count} 轮对话` : '准备开始'
})

const healthInfo = computed(() => {
  if (health.value === 'online') {
    return { label: '服务已连接', detail: 'FastAPI · 流式输出就绪' }
  }
  if (health.value === 'offline') {
    return { label: '服务未连接', detail: '请先启动本地 Agent 服务' }
  }
  return { label: '正在检测服务', detail: '连接 127.0.0.1:8000' }
})

const draftCount = computed(() => Array.from(draft.value).length)
const trimmedCount = computed(() => Array.from(draft.value.trim()).length)
const canSend = computed(
  () =>
    trimmedCount.value > 0 &&
    trimmedCount.value <= MAX_CONTENT &&
    !sending.value &&
    !activeSession.value?.streaming,
)

function selectSession(id: string): void {
  activeId.value = id
  mobileSidebarOpen.value = false
}

function focusComposer(): void {
  inputRef.value?.focus()
}

function startNewChat(): void {
  newChat()
  mobileSidebarOpen.value = false
  void nextTick(focusComposer)
}

async function submit(raw?: string): Promise<void> {
  if (raw === undefined) {
    if (!canSend.value) return
  } else if (sending.value) {
    return
  }
  await sendQuestion(raw)
  await nextTick()
  focusComposer()
}

function onKeydown(event: Event | KeyboardEvent): void {
  if (!(event instanceof KeyboardEvent)) return
  if (event.key !== 'Enter' || event.shiftKey) return
  // 输入法组合阶段的回车用于确认候选词，不能当成发送。
  if (event.isComposing || event.keyCode === 229) return
  event.preventDefault()
  if (canSend.value) void submit()
}

function scrollToBottom(force = false): void {
  if (!force && !stickToBottom.value) return
  const current = chatScroll.value
  if (!current) return
  // 欢迎页高度可能超过一屏（尤其手机上）：这里必须停在顶部，不能沿用聊天页的贴底滚动。
  if (!activeSession.value?.turns.length) {
    if (scrollFrame !== null) cancelAnimationFrame(scrollFrame)
    scrollFrame = null
    current.scrollTop = 0
    return
  }
  if (scrollFrame !== null) return
  scrollFrame = requestAnimationFrame(() => {
    scrollFrame = null
    const el = chatScroll.value
    if (el && activeSession.value?.turns.length) el.scrollTop = el.scrollHeight
  })
}

function onChatScroll(): void {
  const el = chatScroll.value
  if (!el) return
  stickToBottom.value = el.scrollHeight - el.scrollTop - el.clientHeight < 96
}

watch(activeSession, () => {
  stickToBottom.value = true
  scrollToBottom(true)
})

// 流式过程中内容持续长高：只要用户停留在底部附近，就跟着滚下去；用户上翻阅读时不打扰。
watch(
  () => activeSession.value?.turns,
  () => scrollToBottom(),
  { deep: true },
)

function onWindowKeydown(event: KeyboardEvent): void {
  if (event.key === 'Escape' && mobileSidebarOpen.value) mobileSidebarOpen.value = false
}

onMounted(() => {
  scrollToBottom(true)
  window.addEventListener('keydown', onWindowKeydown)
})

onBeforeUnmount(() => {
  if (scrollFrame !== null) cancelAnimationFrame(scrollFrame)
  if (copiedTimer !== null) window.clearTimeout(copiedTimer)
  window.removeEventListener('keydown', onWindowKeydown)
})

function formatClock(timestamp: number): string {
  return new Date(timestamp).toLocaleTimeString('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
}

function formatSessionTime(timestamp: number): string {
  const date = new Date(timestamp)
  const now = new Date()
  if (date.toDateString() === now.toDateString()) return formatClock(timestamp)
  return date.toLocaleDateString('zh-CN', { month: 'numeric', day: 'numeric' })
}

function hasRunningTool(turn: ChatTurn): boolean {
  return turn.processBlocks.some((block) => block.kind === 'tool' && block.state === 'running')
}

function turnStatusLabel(turn: ChatTurn): string {
  if (turn.status === 'streaming') {
    return turn.statusLine || (hasRunningTool(turn) ? '工具执行中' : '思考中')
  }
  if (turn.status === 'done') return '已完成'
  if (turn.status === 'error') return '未完成'
  return '已取消'
}

function processTitle(turn: ChatTurn): string {
  if (turn.status !== 'streaming') return '执行过程'
  return turn.statusLine || (hasRunningTool(turn) ? '工具执行中' : '正在执行')
}

function processSummary(turn: ChatTurn): string {
  const pieces: string[] = []
  const thoughts = thoughtCharCount(turn)
  if (thoughts > 0) pieces.push(`思考 ${thoughts} 字`)
  const tools = toolCount(turn)
  if (tools > 0) pieces.push(`工具 ${tools} 次`)
  const notes = noteCount(turn)
  if (notes > 0) pieces.push(`过程提示 ${notes} 条`)
  if (pieces.length) return pieces.join(' · ')
  if (turn.status === 'streaming') return '等待模型响应…'
  return '未记录执行过程'
}

function toolStateLabel(block: ToolBlock): string {
  const duration = block.durationMs !== null ? ` · ${formatDuration(block.durationMs)}` : ''
  if (block.state === 'running') return '调用中'
  if (block.state === 'error') return `失败${duration}`
  return `完成${duration}`
}

async function confirmDelete(session: ChatSession): Promise<void> {
  const detail =
    session.turns.length > 0
      ? `这会移除 ${session.turns.length} 轮对话，且无法恢复。`
      : '这段对话还没有开始提问，删除后无法恢复。'
  try {
    await ElMessageBox.confirm(detail, `删除「${session.title}」？`, {
      confirmButtonText: '删除',
      cancelButtonText: '保留',
      type: 'warning',
    })
  } catch {
    return
  }
  const removed = await removeSession(session.id)
  if (removed) {
    stickToBottom.value = true
    scrollToBottom(true)
  }
}

function fallbackCopy(text: string): void {
  const textarea = document.createElement('textarea')
  textarea.value = text
  textarea.setAttribute('readonly', '')
  textarea.style.position = 'fixed'
  textarea.style.top = '-9999px'
  document.body.appendChild(textarea)
  textarea.select()
  const ok = document.execCommand('copy')
  textarea.remove()
  if (!ok) throw new Error('copy failed')
}

async function copyAnswer(turn: ChatTurn): Promise<void> {
  const text = answerTextOf(turn)
  if (!text) return
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text)
    } else {
      fallbackCopy(text)
    }
    copiedTurnId.value = turn.id
    if (copiedTimer !== null) window.clearTimeout(copiedTimer)
    copiedTimer = window.setTimeout(() => {
      copiedTurnId.value = ''
      copiedTimer = null
    }, 1800)
  } catch {
    ElMessage.error('复制失败，请手动选择回答文本复制。')
  }
}
</script>

<template>
  <div class="app-shell">
    <div
      v-if="mobileSidebarOpen"
      class="sidebar-backdrop"
      aria-hidden="true"
      @click="mobileSidebarOpen = false"
    ></div>

    <aside class="sidebar" :class="{ 'is-open': mobileSidebarOpen }" aria-label="对话记录侧栏">
      <div class="brand">
        <div class="brand-seal" aria-hidden="true">A</div>
        <div class="brand-text">
          <p class="brand-kicker">REACT WORKBENCH</p>
          <h1 class="brand-name">Agent 手记</h1>
        </div>
        <button
          type="button"
          class="icon-button sidebar-close"
          aria-label="关闭对话列表"
          @click="mobileSidebarOpen = false"
        >
          <el-icon><Close /></el-icon>
        </button>
      </div>

      <div class="brand-rule"></div>

      <button type="button" class="new-chat" @click="startNewChat">
        <span class="new-chat-plus"><el-icon><Plus /></el-icon></span>
        <span>开启新对话</span>
        <span class="new-chat-hint">NEW</span>
      </button>

      <div class="history-head">
        <span>对话记录</span>
        <span class="history-count">{{ String(sessions.length).padStart(2, '0') }}</span>
      </div>

      <nav class="history" aria-label="历史对话">
        <div v-if="!sessions.length" class="history-empty">
          还没有留下提问。<br />
          从一个具体的问题开始吧。
        </div>
        <TransitionGroup v-else name="history-list" tag="ul" class="history-list">
          <li v-for="(session, index) in sessions" :key="session.id" class="history-item">
            <button
              type="button"
              class="history-main"
              :class="{ 'is-active': session.id === activeId }"
              :aria-current="session.id === activeId ? 'true' : undefined"
              @click="selectSession(session.id)"
            >
              <span class="history-index">
                {{ String(sessions.length - index).padStart(2, '0') }}
              </span>
              <span class="history-text">
                <span class="history-title">{{ session.title }}</span>
                <span class="history-sub">
                  {{ session.turns.length }} 轮 · {{ formatSessionTime(session.updatedAt) }}
                  <span v-if="session.streaming" class="history-live">生成中</span>
                </span>
              </span>
            </button>
            <button
              type="button"
              class="history-delete"
              :aria-label="`删除对话：${session.title}`"
              title="删除对话"
              @click="confirmDelete(session)"
            >
              <el-icon><Delete /></el-icon>
            </button>
          </li>
        </TransitionGroup>
      </nav>

      <div class="sidebar-foot">
        <div class="service-card" :class="`is-${health}`">
          <span class="service-dot" aria-hidden="true"></span>
          <div class="service-copy" role="status">
            <p class="service-name">{{ healthInfo.label }}</p>
            <p class="service-detail">{{ healthInfo.detail }}</p>
          </div>
          <button
            type="button"
            class="service-retry"
            title="重新检测连接"
            aria-label="重新检测连接"
            @click="refreshHealth()"
          >
            <el-icon><Refresh /></el-icon>
          </button>
        </div>
        <p class="sidebar-note">ReAct 循环 · 会话保存在当前服务进程内</p>
      </div>
    </aside>

    <main class="main">
      <header class="topbar">
        <button
          type="button"
          class="icon-button menu-button"
          aria-label="打开对话列表"
          @click="mobileSidebarOpen = true"
        >
          <el-icon><Menu /></el-icon>
        </button>
        <div class="topbar-title">
          <p class="topbar-eyebrow">当前对话</p>
          <h2>{{ activeTitle }}</h2>
        </div>
        <div class="topbar-right">
          <span class="turn-pill">{{ activeTurnsLabel }}</span>
          <span class="engine-pill" :class="`is-${health}`">
            <span class="engine-dot" aria-hidden="true"></span>
            {{ health === 'online' ? 'ReAct Agent' : health === 'checking' ? '检测中' : '离线' }}
          </span>
        </div>
      </header>

      <section
        ref="chatScroll"
        class="chat-scroll"
        aria-label="对话内容"
        aria-live="polite"
        @scroll.passive="onChatScroll"
      >
        <div class="chat-column">
          <!-- 新对话：引导与建议问题 -->
          <section v-if="!activeSession" class="welcome">
            <p class="welcome-kicker">REACT AGENT · 一步步思考</p>
            <h2 class="welcome-title">
              把问题写下，<br />
              <span class="welcome-em">让思路慢慢展开。</span>
            </h2>
            <p class="welcome-lead">
              我会先思考，再决定是否调用工具，最后把答案整理给你。<br />
              这里会如实展示每一步，包括那些绕了一点路的尝试。
            </p>

            <div class="suggestion-head">
              <span>不妨从这些问题开始</span>
              <span class="suggestion-rule"></span>
              <span class="suggestion-count">04</span>
            </div>
            <div class="suggestions">
              <button
                v-for="(item, index) in SUGGESTIONS"
                :key="item.id"
                type="button"
                class="suggestion-card"
                :disabled="sending"
                @click="submit(item.prompt)"
              >
                <span class="suggestion-top">
                  <span class="suggestion-index">0{{ index + 1 }}</span>
                  <span class="suggestion-tag">{{ item.label }}</span>
                  <el-icon class="suggestion-arrow"><TopRight /></el-icon>
                </span>
                <span class="suggestion-text">{{ item.prompt }}</span>
              </button>
            </div>
          </section>

          <!-- 对话消息 -->
          <div v-else class="conversation">
            <template v-for="turn in activeSession.turns" :key="turn.id">
              <div class="turn-user">
                <div class="turn-user-meta">
                  <span class="turn-user-label">你</span>
                  <span class="turn-user-time">{{ formatClock(turn.createdAt) }}</span>
                </div>
                <div class="turn-user-bubble">{{ turn.question }}</div>
              </div>

              <article class="turn-agent" :class="`is-${turn.status}`">
                <div class="agent-avatar" aria-hidden="true">A</div>
                <div class="agent-body">
                  <div class="agent-head">
                    <span class="agent-name">Agent</span>
                    <span class="agent-status" :class="`is-${turn.status}`">
                      <span
                        v-if="turn.status === 'streaming'"
                        class="status-dots"
                        aria-hidden="true"
                      >
                        <i></i><i></i><i></i>
                      </span>
                      {{ turnStatusLabel(turn) }}
                    </span>
                  </div>

                  <!-- 可折叠的执行过程：思考 / 行动 / 工具调用 -->
                  <div
                    v-if="turn.processBlocks.length || turn.status === 'streaming'"
                    class="process"
                  >
                    <button
                      type="button"
                      class="process-toggle"
                      :aria-expanded="turn.processOpen"
                      @click="turn.processOpen = !turn.processOpen"
                    >
                      <el-icon
                        class="process-chevron"
                        :class="{ 'is-open': turn.processOpen }"
                      >
                        <ArrowRight />
                      </el-icon>
                      <span class="process-title">{{ processTitle(turn) }}</span>
                      <span class="process-summary">{{ processSummary(turn) }}</span>
                    </button>

                    <div class="process-collapse" :class="{ 'is-open': turn.processOpen }">
                      <div
                        class="process-inner"
                        :inert="turn.processOpen ? undefined : true"
                      >
                        <div class="process-blocks">
                          <div
                            v-if="
                              turn.status === 'streaming' &&
                              !turn.processBlocks.length &&
                              !answerTextOf(turn)
                            "
                            class="process-waiting"
                          >
                            <span class="waiting-mark" aria-hidden="true"></span>
                            Agent 正在读取问题…
                          </div>

                          <template v-for="block in turn.processBlocks" :key="block.id">
                            <div v-if="block.kind === 'thought'" class="node node-thought">
                              <div class="node-label">
                                <span class="node-glyph">思</span>思考
                                <span v-if="!block.done" class="node-live">进行中</span>
                              </div>
                              <div class="node-text thought-text">{{ block.text
                                }}<span
                                  v-if="!block.done && turn.status === 'streaming'"
                                  class="typing-caret"
                                  aria-hidden="true"
                                ></span>
                              </div>
                            </div>

                            <div v-else-if="block.kind === 'action'" class="node node-action">
                              <div class="node-label">
                                <span class="node-glyph">行</span>行动
                                <span v-if="!block.done" class="node-live">进行中</span>
                              </div>
                              <pre class="node-pre">{{ block.text }}</pre>
                            </div>

                            <div
                              v-else-if="block.kind === 'tool'"
                              class="tool-card"
                              :class="`is-${block.state}`"
                            >
                              <div class="tool-head">
                                <span class="tool-icon"><el-icon><Tools /></el-icon></span>
                                <span class="tool-name">{{ block.name }}</span>
                                <span class="tool-state">
                                  <span
                                    v-if="block.state === 'running'"
                                    class="mini-spinner"
                                    aria-hidden="true"
                                  ></span>
                                  {{ toolStateLabel(block) }}
                                </span>
                                <button
                                  type="button"
                                  class="tool-toggle"
                                  :aria-expanded="block.showDetail"
                                  @click="block.showDetail = !block.showDetail"
                                >
                                  {{ block.showDetail ? '收起' : '展开' }}
                                  <el-icon
                                    class="tool-chevron"
                                    :class="{ 'is-open': block.showDetail }"
                                  >
                                    <ArrowRight />
                                  </el-icon>
                                </button>
                              </div>
                              <div
                                class="tool-collapse"
                                :class="{ 'is-open': block.showDetail }"
                              >
                                <div
                                  class="tool-inner"
                                  :inert="block.showDetail ? undefined : true"
                                >
                                  <div class="tool-section">
                                    <p class="tool-section-label">调用参数</p>
                                    <pre class="tool-pre">{{ prettyValue(block.arguments) }}</pre>
                                  </div>
                                  <div class="tool-section">
                                    <p class="tool-section-label">工具返回</p>
                                    <pre v-if="block.output" class="tool-pre">{{ block.output }}</pre>
                                    <p v-else class="tool-empty">
                                      {{ block.state === 'running' ? '等待返回…' : '（无返回内容）' }}
                                    </p>
                                  </div>
                                </div>
                              </div>
                            </div>

                            <div
                              v-else
                              class="node-note"
                              :class="`is-${block.tone}`"
                            >
                              <el-icon>
                                <WarningFilled v-if="block.tone === 'error'" />
                                <InfoFilled v-else />
                              </el-icon>
                              <div>
                                <p class="note-title">{{ block.title }}</p>
                                <p class="note-text">{{ block.text }}</p>
                              </div>
                            </div>
                          </template>
                        </div>
                      </div>
                    </div>
                  </div>

                  <!-- 最终回答 -->
                  <div
                    v-if="answerTextOf(turn)"
                    class="answer"
                    :class="{ 'is-live': turn.status === 'streaming' && !turn.finalAnswer }"
                  >
                    <div class="answer-stamp"><span>AGENT ANSWER</span></div>
                    <div class="answer-text">{{ answerTextOf(turn) }}</div>
                    <div v-if="turn.status === 'done'" class="answer-actions">
                      <button
                        type="button"
                        class="copy-button"
                        :class="{ 'is-copied': copiedTurnId === turn.id }"
                        @click="copyAnswer(turn)"
                      >
                        <el-icon>
                          <Check v-if="copiedTurnId === turn.id" />
                          <CopyDocument v-else />
                        </el-icon>
                        {{ copiedTurnId === turn.id ? '已复制' : '复制回答' }}
                      </button>
                    </div>
                  </div>

                  <div
                    v-if="turn.status === 'done' && !answerTextOf(turn)"
                    class="answer-empty"
                  >
                    <el-icon><InfoFilled /></el-icon>
                    <span>这一轮没有生成最终回答，可以重新提问，或换一种说法。</span>
                  </div>

                  <div v-if="turn.status === 'error'" class="turn-error" role="alert">
                    <el-icon><WarningFilled /></el-icon>
                    <div>
                      <p class="turn-error-title">这一轮没有顺利完成</p>
                      <p class="turn-error-text">
                        {{ turn.error || 'Agent 运行失败，请稍后重试。' }}
                      </p>
                    </div>
                  </div>

                  <div v-if="turn.status === 'canceled'" class="turn-canceled">
                    {{ turn.error || '本次回答已取消。' }}
                  </div>
                </div>
              </article>
            </template>
          </div>
        </div>
      </section>

      <footer class="composer-dock">
        <div class="composer-wrap">
          <div v-if="health === 'offline'" class="offline-banner" role="alert">
            <span class="offline-icon"><el-icon><WarningFilled /></el-icon></span>
            <div class="offline-copy">
              <p>后端服务未连接</p>
              <span>
                请在项目根目录启动
                <code>uvicorn src.web.app:app --port 8000</code>
              </span>
            </div>
            <button type="button" class="offline-retry" @click="refreshHealth()">
              重新检测
            </button>
          </div>

          <form
            class="composer"
            :class="{ 'is-streaming': activeSession?.streaming }"
            @submit.prevent="submit()"
          >
            <el-input
              ref="inputRef"
              v-model="draft"
              class="composer-input"
              type="textarea"
              resize="none"
              :autosize="{ minRows: 1, maxRows: 5 }"
              :maxlength="MAX_CONTENT"
              placeholder="写下你的问题…"
              aria-label="输入你的问题"
              @keydown="onKeydown"
            />
            <div class="composer-bar">
              <div class="composer-hints">
                <span class="hint-desktop"><kbd>Enter</kbd> 发送</span>
                <span class="hint-sep">·</span>
                <span class="hint-desktop"><kbd>Shift</kbd> + <kbd>Enter</kbd> 换行</span>
                <span v-if="activeSession?.streaming" class="composer-stream-note">
                  <span class="status-dots" aria-hidden="true"><i></i><i></i><i></i></span>
                  回答生成中，可继续输入
                </span>
              </div>
              <div class="composer-actions">
                <span class="char-count" :class="{ 'is-near': draftCount > MAX_CONTENT - 500 }">
                  {{ draftCount }} / {{ MAX_CONTENT }}
                </span>
                <el-button
                  class="send-button"
                  native-type="submit"
                  circle
                  :loading="sending || !!activeSession?.streaming"
                  :disabled="!canSend"
                  aria-label="发送问题"
                >
                  <el-icon v-if="!(sending || activeSession?.streaming)"><Promotion /></el-icon>
                </el-button>
              </div>
            </div>
          </form>

          <p class="composer-footnote">
            回答由大模型生成，工具调用结果来自实时接口，请自行核对关键信息。
          </p>
        </div>
      </footer>
    </main>
  </div>
</template>
