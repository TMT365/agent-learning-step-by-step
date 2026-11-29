"""
**Renderer 抽象接口**：展示层的契约。

业务层（src/agent）只认这个接口，不认任何具体实现。
具体实现（RichRenderer / 未来的 TextualRenderer）由组合根（src/cli）注入。

这样做的直接好处：
    - 想换 UI 库 = 新增一个类，业务层零改动；
    - 测试可以塞一个「记录型」假实现，断言收到的事件序列，而不是断言终端输出；
    - agent 层保持零 UI 依赖，能当普通库被别的项目引用。

约定：
    - ``start()`` / ``stop()`` 必须成对调用，且幂等；
    - ``emit()`` 可能被高频调用（流式分片），实现里不要做重活；
    - 实现类应容忍乱序或缺失的事件（不要因为少一个 final 就崩）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from src.core.events import AgentEvent


class Renderer(ABC):
    """事件渲染器。"""

    @abstractmethod
    def start(self) -> None:
        """开始一次会话渲染。幂等。"""

    @abstractmethod
    def stop(self) -> None:
        """结束会话渲染，把未固化的内容收尾。幂等。"""

    @abstractmethod
    def emit(self, event: AgentEvent) -> None:
        """处理单个事件。

        流式场景下，同一段内容会收到多个带相同 ``stream_id`` 的分片事件；
        实现方负责把它们归并到同一个渲染块里原地更新。
        """

    @abstractmethod
    def render(self, events: Iterable[AgentEvent]) -> None:
        """一次性渲染一组完整事件。

        用于非流式回放、或者测试里把一段事件序列直接画出来。
        """

    # ---- 可选能力 ----
    # 上层用这些方法探测实现提供哪些额外能力，而不是 isinstance 判断具体类。

    def supports_live(self) -> bool:
        """是否支持「原地刷新」式动态渲染。默认不支持。"""
        return False

    def set_busy(self, busy: bool) -> None:
        """切换「正在忙」状态（例如状态栏显示 spinner）。默认无操作。"""

    def pause(self) -> None:
        """临时让出终端（等待用户输入时调用）。

        为什么需要它：
            动态渲染（Live）会在终端底部占一块区域，并且持续重画。
            如果在这期间读输入，输入框会被重画擦掉 ——
            表现就是「输入的字符看不见，按回车才出现」。

        实现方应该在 pause() 时把动态区收起来，resume() 时再恢复。
        默认实现是空操作 —— 不支持动态渲染的实现本来就没有冲突。
        """
        return None

    def resume(self) -> None:
        """恢复终端（pause 的逆操作）。默认空操作。"""
        return None

    def abort(self) -> None:
        """丢弃未终结的流式输出（用户中断当前回答时调用）。

        默认空实现 —— 只有需要维护「活动块」状态的渲染器才必须实现它，
        否则被中断的那一轮会在下一轮被错误地续写。
        """
        return None


class NullRenderer(Renderer):
    """什么都不做的渲染器。

    用途：
        - agent 作为库被别处引用时，可以塞一个 NullRenderer 彻底静音；
        - 测试里断言「不发事件时输出为空」。
    """

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def emit(self, event: AgentEvent) -> None:
        pass

    def render(self, events: Iterable[AgentEvent]) -> None:
        for _ in events:
            pass


class RecordingRenderer(Renderer):
    """把收到的事件记下来的渲染器（测试用）。

    它同时是一个「可断言的事件收集器」，让测试可以验证业务层
    到底发出了哪些事件、顺序如何、stream_id 是否正确归并。
    """

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []
        self.started = False
        self.stopped = False
        self.busy_states: list[bool] = []

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def emit(self, event: AgentEvent) -> None:
        self.events.append(event)

    def render(self, events: Iterable[AgentEvent]) -> None:
        for event in events:
            self.emit(event)

    def set_busy(self, busy: bool) -> None:
        self.busy_states.append(busy)

    # -- 断言辅助 --

    def types(self) -> list[str]:
        """按顺序返回事件类型名列表。"""
        return [str(e.type) for e in self.events]

    def of_type(self, event_type: object) -> list[AgentEvent]:
        """筛出某一类事件。"""
        return [e for e in self.events if e.type == event_type]

    def text_of_type(self, event_type: object) -> str:
        """把某一类事件的文本拼起来。"""
        return "".join(e.text for e in self.of_type(event_type))


__all__ = ["Renderer", "NullRenderer", "RecordingRenderer"]
