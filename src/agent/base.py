from typing import Callable

from src.core.events import AgentEvent, EventType
from src.llm import LLM
from src.memory import Memory, LongTermMemory, AgentMemoryError
from openai.types.chat import ChatCompletionMessageParam

# 事件接收器：一个可调用对象，收到 AgentEvent。
# 组合根（src/cli）会传一个 UI 的 sink 进来；不传就是 None，行为与改造前一致。
EventSink = Callable[[AgentEvent], None]

class Agent:
    def __init__(self, llm: LLM, max_steps: int = 5, max_retry_count: int = 3, history_turns: int = 10,
                 event_sink: EventSink | None = None,
                 long_term_memory: LongTermMemory | None = None):
        """
        :param long_term_memory: 可选的长期记忆实例。不传时沿用默认的 ``./memory/memory.json``；
            多会话宿主（如 Web 适配层）可以注入独立的实例，避免互相串写。
        """
        self._llm = llm
        self._max_steps = max_steps
        self._max_retry_count = max_retry_count
        self._history_turns = history_turns

        # UI 事件出口。没有 sink 时本类保持「零 UI 依赖」，
        # 既能当普通库被别的项目引用，现有测试也完全不受影响。
        self._event_sink = event_sink

        if long_term_memory is not None:
            self._long_memory: LongTermMemory = long_term_memory
        else:
            try:
                self._long_memory = LongTermMemory()
            except AgentMemoryError as e:
                self._notify(EventType.ERROR, str(e))

        self._history: list[ChatCompletionMessageParam] = []

        try:
            if self._long_memory.load_memory():
                # 改进后每一轮对话就是包括了从输入开始到输出结束的所有信息
                self._history = self._long_memory.get_history()[-self._history_turns * 2:]
        except AgentMemoryError as e:
            self._notify(EventType.ERROR, str(e))

        self._context: Memory

        # 轮次计数：初始为 0（0 是 system prompt 的位置，不算一轮）。
        # 每问一次由 run() 开头 +1，于是 turn_id = 用户发起的第几轮询问。
        # 短期记忆按 turn_id 分轮存，截断时按轮丢最老的。
        self._turn_count = 0

    @staticmethod
    def _format_history(history: list[ChatCompletionMessageParam]) -> str:
        """长期记忆里的历史问答渲染成一段可以塞进 system prompt 的文本。"""
        if not history:
            return ""

        lines = ["以下是之前几轮对话的记录（回答问题时可以引用其中的事实）:"]
        for message in history:
            role = message.get("role", "assistant")
            content = str(message.get("content", "")).strip()
            if content:
                lines.append(f"{role}: {content}")

        if len(lines) == 1:
            return ""
        # 前后各留一个空行，方便和模板里其它段落隔开
        return "\n" + "\n".join(lines) + "\n"

    def _notify(self, event_type: EventType, text: str = "", *,
                stream_id: str | None = None, final: bool = False, **meta) -> None:
        """发出一条 UI 事件。

        这是 Agent 面向展示层的**唯一**出口。没有 sink 时静默丢弃
        （保持库可复用，也保证旧行为不变）。

        :param event_type: 事件种类
        :param text: 正文
        :param stream_id: 流式归并键；同一段内容的所有分片用同一个值
        :param final: 该段流式内容是否已结束
        :param meta: 附加信息（工具名、耗时、错误类型…）
        """
        if self._event_sink is None:
            return
        self._event_sink(AgentEvent(
            type=event_type, text=text, meta=meta,
            stream_id=stream_id, final=final,
        ))

    def _save_to_long_memory(self, question: str, answer: str) -> None:
        """把这一轮问答写进长期记忆（存盘失败不影响主流程）。"""
        try:
            self._long_memory.append_new_qa([
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ])
            self._long_memory.save_memory()
        except Exception as e:
            # 有 sink 时 UI 会显示，没 sink 时保持静默（不再往 stdout 喷字）。
            self._notify(EventType.ERROR, f"[长期记忆] 保存失败: {e}")

    def clear(self):
        self._context.clear()
        # 本次阶段会话，长期记忆清空
        self._long_memory.clear()
        self._history = []
        # 轮次计数也归零：短期记忆已经被 clear 清成「只剩 system prompt」，
        # 下一轮从 1 重新数，turn_id 才和记忆里的轮次对得上。
        self._turn_count = 0
