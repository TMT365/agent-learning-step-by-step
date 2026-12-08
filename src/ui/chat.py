"""
**会话视图**：管理「哪些内容已经固化、哪些还在流式更新」。

1.这是 RichRenderer 的脑子。核心概念
    - 已固化块（committed）—— 一次性打印，之后不再动。
    - 活动块（active）      —— 还在流式更新，用 Live 原地刷新。

2.为什么需要这个区分：
    流式的思考过程每来一片就要重画一次。如果每片都 print 一次，屏幕上就是一堆重复行；如果每次都清屏重画全部历史，又会闪烁。正确做法是：历史部分固化输出，只有「当前正在长的那一块」用 Live 原地更新。

3.流式归并靠 ``stream_id``：
    同一个 stream_id 的分片累积到同一个活动块里；
    收到 ``final=True`` 的分片时，把它固化下来（打印出去，转成历史）。

4.两种运行模式：
    交互模式（有 TTY）—— 用 Live 做原地刷新，效果最好。
    非交互模式（管道 / CI）—— 不用 Live，每个块完成时直接打印，
    输出是干净的行式日志，不含 ANSI 控制字符。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from rich.console import Group, RenderableType
from rich.live import Live
from rich.text import Text

from src.core.events import AgentEvent, EventType
from src.ui import widgets
from src.ui.console import get_console, is_interactive

# 会被 Live 原地刷新的事件类型。
# 注意 TOOL_RESULT 也在列：它和 TOOL_CALL 共用一个 stream_id，
# 必须走同一条路径，才能把结果填回同一张卡。
_STREAMABLE = {
    EventType.THOUGHT,
    EventType.ANSWER,
    EventType.ACTION,
    EventType.TOOL_CALL,
    EventType.TOOL_RESULT,
}


@dataclass
class _Block:
    """一个渲染块。

    kind     —— 决定用哪种样式渲染
    text     —— 累积的正文
    meta     —— 附加信息（工具名、参数、耗时等）
    final    —— 是否已结束
    """

    kind: EventType
    text: str = ""
    meta: dict = field(default_factory=dict)
    final: bool = False

    def renderable(self) -> RenderableType:
        """把累积状态画成可视单元。"""
        event = AgentEvent(type=self.kind, text=self.text, meta=self.meta, final=self.final)
        if self.kind is EventType.TOOL_CALL:
            return widgets.tool_call_card(event)
        if self.kind is EventType.THOUGHT:
            return widgets.thought_block(self.text)
        if self.kind is EventType.ACTION:
            return widgets.action_block(self.text)
        if self.kind is EventType.ANSWER:
            return widgets.assistant_message(self.text)
        return widgets.event_to_renderable(event) or Text(self.text)


class ChatView:
    """会话视图：维护已固化块与活动块，负责输出。"""

    def __init__(self, console=None) -> None:
        self._console = console or get_console()
        self._interactive = is_interactive()
        self._live: Live | None = None
        # stream_id -> _Block
        self._active: dict[str, _Block] = {}
        # 已经打印出去的历史内容（只做记录，方便调试和测试）
        self._committed: list[RenderableType] = []
        # pause() 时暂存的活动块，resume() 时贴回动态区
        self._paused_blocks: list[_Block] = []

    # ---- 生命周期 ----

    def start(self) -> None:
        """开始会话。非交互环境不开 Live（避免日志里出现控制字符）。"""
        if self._interactive and self._live is None:
            self._live = Live(console=self._console, refresh_per_second=12, transient=False)
            self._live.start() #type:ignore

    def stop(self) -> None:
        """结束会话：固化所有活动块，关闭 Live。"""
        self._flush_all()
        if self._live is not None:
            self._live.stop()
            self._live = None

    def abort(self) -> None:
        """丢弃「还没终结」的活动块（用户按 Ctrl-C 中断当前回答时调用）。

        为什么是**丢弃**而不是固化：
            1. 中断时活动块里只有半截内容，固化成正式输出会让人以为回答已完整；
            2. 更关键的是 **stream_id 每轮会复用** —— ReAct 的流式 id 是``answer:1`` 这种（step 每轮从 1 重新数）。如果上一个被中断的块还留在 ``_active`` 里，下一轮同 id 的分片会**续写到这个旧块**上，屏幕上就会出现上一轮的残留文字。所以必须清干净。
        """
        self._active.clear()
        self._paused_blocks.clear()
        self._refresh_live()

    # ---- 临时让出终端 ----

    def pause(self) -> None:
        """临时收起动态区，把终端让给用户输入。

        为什么必须这么做（实测踩过的坑）：
            Live 会在终端底部占一块区域，并以 refresh_per_second 的频率重画。
            如果在这期间读输入，prompt_toolkit 画出来的输入框会被
            Live 的下一次重画覆盖 —— 现象是「敲的字看不见，回车才出现」。

        这里用 transient=True 起一个临时 Live：
            - transient=True → stop() 时不把动态区内容留在屏幕上；
            - 活动块的内容会在 resume() 里重新贴回动态区，不会丢。
        """
        if self._live is None:
            return
        self._paused_blocks = list(self._active.values())
        self._live.stop()
        self._live = None

    def resume(self) -> None:
        """恢复动态区（pause 的逆操作）。"""
        if self._live is not None:
            return
        if not self._interactive:
            return
        self._live = Live(
            console=self._console,
            refresh_per_second=12,
            transient=True,
        )
        self._live.start() #type:ignore
        self._refresh_live()

    # ---- 事件入口 ----

    def emit(self, event: AgentEvent) -> None:
        """处理一个事件。"""
        if event.type is EventType.STATUS:
            # 状态消息是瞬时的，打印出来即可，不参与活动块管理
            self._print(widgets.status_block(event.text))
            return

        if event.type is EventType.STREAM_RESET:
            # 本轮流式内容作废（LLM 重试）：把这条流已经攒下的内容丢掉
            self._reset_stream(event.stream_id)
            return

        if event.stream_id and event.type in _STREAMABLE:
            self._handle_stream(event)
            return

        # 非流式事件：直接固化输出
        renderable = widgets.event_to_renderable(event)
        if renderable is None:
            return
        self._committed.append(renderable)
        self._print(renderable)

    # ---- 内部实现 ----

    def _handle_stream(self, event: AgentEvent) -> None:
        """处理一个流式分片。"""
        assert event.stream_id is not None
        block = self._active.get(event.stream_id)

        # 工具调用是「两段式」的：先 TOOL_CALL（开始调用），再 TOOL_RESULT（执行结果），
        # 两者共用同一个 stream_id，视觉上是**同一张卡被填满**，
        # 而不是先出一张调用卡、再出一张结果卡。
        if block is not None and block.kind is EventType.TOOL_CALL and event.type is EventType.TOOL_RESULT:
            block.kind = EventType.TOOL_CALL
            block.text = event.text
            block.final = True
            if event.meta:
                block.meta.update(event.meta)
            self._commit_block(block)
            return

        # 同一个 stream_id 但类型变了（比如先 thought 后 answer）→ 另起一块
        if block is not None and block.kind is not event.type:
            self._commit_block(block)
            block = None

        if block is None:
            block = _Block(kind=event.type)
            self._active[event.stream_id] = block

        if event.final:
            # 终结事件的语义是「这条流的最终内容」，
            # 而不是「再追加一段」。所以是替换而不是累加 ——
            # 否则流式已经显示过的内容会和最终内容重复。
            block.text = event.text
            block.final = True
            if event.meta:
                block.meta.update(event.meta)
            self._commit_block(block)
            return

        block.text += event.text
        if event.meta:
            block.meta.update(event.meta)
        self._refresh_live()

    def _reset_stream(self, stream_id: str | None) -> None:
        """丢弃某条流已经累积的内容（LLM 重试 → 本轮重来）。

        为什么必须真的删掉块，而不是「记下来、下次覆盖」：
            ReAct 的 stream_id 是 ``answer:1`` 这种，每轮问答都会复用。
            失败那次的内容如果还留在活动块里，重试后的新分片会**续写**到它后面，
            屏幕上就会出现「上半截失败内容 + 下半截重试内容」拼成的一段话。
        """
        if not stream_id:
            return

        block = self._active.pop(stream_id, None)
        if block is None:
            return

        # pause() 期间活动块还挂在 _paused_blocks 上，一起摘掉
        self._paused_blocks = [b for b in self._paused_blocks if b is not block]
        self._refresh_live()

    def _commit_block(self, block: _Block) -> None:
        """把一个块固化成历史内容：打印出去，并从活动块里移除。"""
        renderable = block.renderable()
        self._committed.append(renderable)
        # 反查 stream_id 有点绕 —— 直接遍历找到并删掉更直白
        for key, value in list(self._active.items()):
            if value is block:
                del self._active[key]
                break
        self._print(renderable)
        # 必须刷新动态区：Live 里还留着这个块的旧画面，
        # 不刷新的话，会话结束时 Live.stop() 会把它再输出一遍（内容重复）。
        self._refresh_live()

    def _flush_all(self) -> None:
        """把所有还没固化的活动块固化掉（会话结束时调用）。"""
        for block in list(self._active.values()):
            renderable = block.renderable()
            self._committed.append(renderable)
            self._print(renderable)
        self._active.clear()
        self._refresh_live()

    def _refresh_live(self) -> None:
        """刷新 Live 区域。"""
        if self._live is None:
            return
        if not self._active:
            # 没有活动块了 → Live 区域留空
            self._live.update(Text(""))
            return

        parts: list[RenderableType] = [block.renderable() for block in self._active.values()]
        self._live.update(Group(*parts))

    def _print(self, renderable: RenderableType) -> None:
        """把内容输出到终端。

        Live 活跃时不需要（也不应该）先 stop 再 start：
        Rich 的 Live 通过 console 的 render hook 自动把新内容
        渲染到动态区**上方**，内容只出现一次，也不会闪烁。
        """
        self._console.print(renderable)


__all__ = ["ChatView"]
