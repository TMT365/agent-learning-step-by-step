"""
**RichRenderer**：基于 Rich 的 Renderer 实现。

这是本期的默认展示实现。职责边界：

    - Renderer（接口）   —— 定义「能做什么」
    - ChatView（会话视图）—— 定义「怎么组织内容」
    - RichRenderer        —— 定义「用哪个 Console、什么时候 start/stop」

可插拔性：想换成 Textual，只需要写一个同样实现 Renderer 的类，
agent 层和 CLI 层都不用动。
"""
from __future__ import annotations

from typing import Iterable

from rich.console import Console

from src.core.events import AgentEvent, EventType
from src.ui.chat import ChatView
from src.ui.console import get_console
from src.ui.renderer import Renderer


class RichRenderer(Renderer):
    """用 Rich 渲染 Agent 事件流。"""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or get_console()
        self._view = ChatView(self._console)
        self._started = False

    # ---- 生命周期 ----

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._view.start()

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        self._view.stop()

    # ---- 渲染 ----

    def emit(self, event: AgentEvent) -> None:
        self._view.emit(event)

    def render(self, events: Iterable[AgentEvent]) -> None:
        """一次性渲染一组事件。

        注意：这里不走 Live 的流式路径 —— 调用方给的是「完整事件序列」，
        我们直接顺序输出，避免半路固化造成视觉断裂。
        """
        for event in events:
            self._view.emit(event)

    def supports_live(self) -> bool:
        return True

    def pause(self) -> None:
        """等待用户输入时收起动态区，避免和输入框抢终端光标。"""
        self._view.pause()

    def resume(self) -> None:
        """恢复动态区。"""
        self._view.resume()

    def abort(self) -> None:
        """丢弃未终结的流式输出（Ctrl-C 中断当前回答时调用）。"""
        self._view.abort()

    def set_busy(self, busy: bool) -> None:
        """忙碌状态目前只是状态栏的一行提示。"""
        if busy:
            self._view.emit(
                AgentEvent(type=EventType.STATUS, text="⏳ 处理中…")
            )
        else:
            self._view.emit(
                AgentEvent(type=EventType.STATUS, text="")
            )


__all__ = ["RichRenderer"]
