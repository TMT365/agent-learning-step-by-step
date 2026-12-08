"""
**契约层**：Agent 业务层与 UI 展示层之间的唯一约定。

这个模块刻意做到「零依赖」：
    - 只用标准库（dataclasses / enum / typing）
    - 不 import rich / textual
    - 不 import src.agent / src.llm / src.function_call
    - 不做任何 IO

为什么放在 src/core 而不是 src/ui：
    - 业务层（src/agent）要 import 它，展示层（src/ui）也要 import 它。
    - 放在任何一个有业务含义的包里，都会让另一侧形成「跨层依赖」。
    - src/core 是中立层，agent 和 ui 都只依赖它，彼此互不依赖。

**加新事件类型时的规矩**：
    1. 在 EventType 里加一个枚举成员；
    2. 不要往 AgentEvent 上加字段 —— 用 meta 字典装附加信息；
    3. meta 里的键用 meta 常量（见下方 META_* 约定），避免各处拼错字符串。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    """Agent 在一次问答过程中可能发出的事件种类。

    用 ``str`` 继承是刻意的：事件要能直接 json.dumps 给日志/遥测用，
    而 ``EventType.THOUGHT == "thought"`` 在测试里断言也很方便。
    """

    USER_INPUT = "user_input"
    """用户输入的一整条消息。"""

    THOUGHT = "thought"
    """模型的思考过程。通常需要折叠起来，因为又长又不重要。"""

    ACTION = "action"
    """ReAct 协议里的 ``Action: xxx``。"""

    TOOL_CALL = "tool_call"
    """要调用某个工具（含工具名与参数）。"""

    TOOL_RESULT = "tool_result"
    """工具执行结果（含是否出错）。"""

    ANSWER = "answer"
    """最终答案，用户可见。"""

    ERROR = "error"
    """错误信息。"""

    NOTICE = "notice"
    """流程提示，例如「已达最大步数」「失败次数过多」。"""

    STREAM_RESET = "stream_reset"
    """本轮流式内容作废 —— UI 层应丢弃该 ``stream_id`` 已经累积的内容。

    什么时候发：
        LLM 调用失败要重试时，重试之前的那些分片已经作废了（它们来自一次
        失败的尝试）。如果不告诉 UI，屏幕上就会留下上半截失败内容，
        紧接着又出现重试后的新内容 —— 两段拼在一起看着像一段。

    怎么用：
        ``stream_id`` 指明要丢弃哪一条流；``text`` 不需要内容。
    """

    STATUS = "status"
    """状态栏消息，例如「正在调用 xxx 模型」。通常是瞬时的，不是正文。"""

    def __str__(self) -> str:  # pragma: no cover - 仅用于日志可读性
        return self.value


# ---------------------------------------------------------------------------
# meta 字典的键约定
# ---------------------------------------------------------------------------
# 约定：小写字符串常量，用大写命名。跨层传递时拼错字符串是这类设计最常见的坑，
# 所以集中定义在这里，agent 层和 ui 层都从这里取。

META_TOOL_NAME = "tool_name"
"""工具名（TOOL_CALL / TOOL_RESULT 用）。"""

META_ARGUMENTS = "arguments"
"""工具参数（TOOL_CALL 用）。"""

META_DURATION_MS = "duration_ms"
"""耗时毫秒数（TOOL_RESULT 用）。"""

META_ERROR_KIND = "error_kind"
"""错误分类（ERROR / TOOL_RESULT 用），对应 function_call.errors 里的 kind。"""

META_STEP = "step"
"""当前是第几步（从 1 开始）。"""

META_MODEL = "model"
"""模型名（STATUS 用）。"""

META_OK = "ok"
"""工具是否执行成功（TOOL_RESULT 用，布尔值）。"""

META_TITLE = "title"
"""面板标题（NOTICE 等）。"""


@dataclass(slots=True)
class AgentEvent:
    """Agent 发出的一条事件。是用来专门处理 Agent 的输出信息的。根据不同的输出信息给其构造成不同的 AgentEvent 类型。

    **流式分片怎么归并**：
        LLM 是流式返回的，同一段内容（思考 / 答案）会被切成很多小片。属于同一段的片共享同一个 ``stream_id``，UI 层据此把它们归并到同一个渲染块里原地更新，而不是刷出一堆重复行。

    **meta 为什么不加字段而是字典**：
        每种事件要带的附加信息都不同（工具名、耗时、错误类型…）。加字段会让事件类无限膨胀；用字典则由各层自己约定键名。新增事件类型时通常不需要动这个类。
    """

    type: EventType
    """事件种类。"""

    text: str = ""
    """正文内容。流式场景下每一片只带一小段。"""

    meta: dict[str, Any] = field(default_factory=dict)
    """附加信息，键名见上方 META_* 常量。"""

    stream_id: str | None = None
    """流式归并键。同一段内容的所有分片用同一个值；None 表示独立事件。"""

    final: bool = False
    """该事件流是否已结束。UI 层收到 final=True 后可以固化渲染块
    （比如把思考过程折叠成一行摘要）。"""

    def with_meta(self, **extra: Any) -> "AgentEvent":
        """返回补上 meta 后的副本（不修改自身）。

        用来在事件构造点写清楚附加信息，而不用到处手工拼字典：
            AgentEvent(type=EventType.TOOL_RESULT, text=obs,
                       **AgentEvent.meta_of(...))
        """
        merged = {**self.meta, **extra}
        return AgentEvent(
            type=self.type,
            text=self.text,
            meta=merged,
            stream_id=self.stream_id,
            final=self.final,
        )


__all__ = [
    "EventType",
    "AgentEvent",
    "META_TOOL_NAME",
    "META_ARGUMENTS",
    "META_DURATION_MS",
    "META_ERROR_KIND",
    "META_STEP",
    "META_MODEL",
    "META_OK",
    "META_TITLE",
]
