"""
**通用交互循环**：CLI 层的公共部分。

这一层是**组合根(composition root)**：它知道 UI 实现（Rich）、
知道 Agent 实现（ReAct / FunctionCall）、负责把它们组装起来。
业务层和 UI 层互相都不认识对方，只有这一层两头都认识。

----

    - src/cli/app.py     ← 通用循环（与具体 Agent 无关）
    - src/cli/react_app.py    ← ReAct 模式的入口
    - src/cli/fun_call_app.py ← Function Call 模式的入口

交互循环原本在 src/agent/react.py 和 src/agent/fun_call.py 里各写了一份，
现在合并成这一份 —— DRY，而且以后加第三种 Agent 也不用再抄一遍循环。

关于「读输入」的一个坑（实测踩过）：
Rich 的动态渲染（Live）和终端输入框会抢同一个光标。如果 Live 一直开着，边打字边重画的动态区会把输入框擦掉 ——现象是「敲的字看不见，按回车才一次性出现」。

所以这里的约定是：**读输入前 renderer.pause()，读完 renderer.resume()**。等待输入动态区本来就是空的，收起来没有任何视觉损失。
"""
from __future__ import annotations

from typing import Protocol # 任何具有匹配属性/方法的类都自动被视为该协议的子类型——不需要显式继承

from rich.console import Console

from src.core.events import AgentEvent
from src.ui.console import get_console
from src.ui.renderer import Renderer
import asyncio

# 退出指令
EXIT_COMMANDS = {"q", "quit", "exit"}
# 清空上下文的指令
CLEAR_COMMANDS = {"clear"}

# 输入框默认提示符（只留一个 >，提示文字交给启动语和帮助命令）
DEFAULT_PROMPT_TEXT = "> "


# 默认输入框实例（跨轮复用，否则 prompt_toolkit 的输入历史每轮都会丢）
_default_input_box = None


async def prompt(text: str = DEFAULT_PROMPT_TEXT) -> str:
    """读一行用户输入（模块级入口）。

    ----

    为什么保留这个薄薄的一层：

    - 交互循环的历史测试都是 patch 这个模块级名字来喂假输入的，
    - 它同时也是「默认输入实现」的挂载点 —— 默认走 Rich 风格的输入框，
    - 将来要换别的输入方式（web / GUI / 文件）也只改这里。

    ----

    提示文字变化时重建实例（正常情况只建一次），
    这样 prompt_toolkit 的输入历史能在多轮之间保留。
    """
    global _default_input_box

    from src.ui.prompt import InputBox

    if _default_input_box is None or _default_input_box.prompt_text != text: #type:ignore
        _default_input_box = InputBox(prompt_text=text)

    ask = await _default_input_box.ask()
    return ask.strip()


class SupportsRun(Protocol):
    """ChatApp 只依赖这个最小接口，而不是具体的 Agent 类。

    这样 ChatApp 对 ReActAgent / FunctionCall / 未来的任何 Agent 都能用，
    也让测试能塞一个假 Agent 进来。
    """

    async def run(self, question: str) -> str: ...

    def clear(self) -> None: ...


class ChatApp:
    """一个交互式终端会话。

    职责：
        1. 读用户输入（走 Rich 风格的输入框）；
        2. 处理退出 / 清空等控制指令；
        3. 把 Agent 产生的事件交给 Renderer 渲染。

    它**不关心** Agent 内部怎么实现，也**不关心**用哪个 UI 库。
    """

    def __init__(
        self,
        agent: SupportsRun,
        renderer: Renderer | None = None,
        console: Console | None = None,
        prompt_text: str = DEFAULT_PROMPT_TEXT,
        input_box=None,
    ) -> None:
        self._agent = agent
        self._renderer = renderer
        self._console = console or get_console()
        self._prompt_text = prompt_text
        # 输入框：默认留空 → _ask() 走模块级 prompt()（即 Rich 风格输入框）。
        # 显式传入 input_box 时以它为准，方便测试与将来换别的输入实现。
        self._input_box = input_box

    # ---- 事件出口 ----

    def _on_event(self, event: AgentEvent) -> None:
        """Agent 事件的处理器 —— 作为 event_sink 注入 Agent。"""
        if self._renderer is not None:
            self._renderer.emit(event)

    # ---- 主循环 ----

    async def run(self) -> None:
        """进入交互循环，直到用户退出。"""
        if self._renderer is not None:
            self._renderer.start()

        try:
            self._console.print("[bold cyan]Agent[/bold cyan] 已启动，输入 [bold]q[/bold] 退出，输入 [bold]clear[/bold] 清空上下文。")

            while True:
                try:
                    user_input = await self._ask()
                except (EOFError, KeyboardInterrupt):
                    # Ctrl-D / Ctrl-C：正常退出，不要喷一屏 traceback
                    self._console.print("\n[dim]再见。[/dim]")
                    break

                if not user_input:
                    continue

                lowered = user_input.lower()
                if lowered in EXIT_COMMANDS:
                    self._console.print("[bold cyan]GoodBye![/bold cyan]")
                    break

                if lowered in CLEAR_COMMANDS:
                    self._agent.clear()
                    self._console.print("[dim]上下文已清空。[/dim]")
                    continue

                await self._handle_turn(user_input)
        except KeyboardInterrupt:
            # 兜底：个别情况下 Ctrl-C 会落在上面的 try/except 之外
            # （比如正好在 print 里）。这里统一收口，不打印 traceback。
            self._console.print("\n[dim]再见。[/dim]")
        finally:
            if self._renderer is not None:
                self._renderer.stop()

    async def _ask(self) -> str:
        """读一行输入。

        ----

        1. 读输入前把动态区收起来（pause），读完再放回去（resume）——否则动态区的重画会把输入框擦掉（敲的字看不见）。

        2. **输入来源**：显式传入的 ``input_box`` 优先；否则走模块级 ``prompt``，也就是默认的 Rich 风格输入框。

        统一在这里做 strip：不管输入从哪来，返回的都是干净文本。
        """
        if self._renderer is not None:
            self._renderer.pause()

        await asyncio.sleep(0.05)

        try:
            if self._input_box is not None:
                text = await self._input_box.ask()
            else:
                text = await prompt(self._prompt_text)
            return text.strip()
        finally:
            if self._renderer is not None:
                self._renderer.resume()

    async def _handle_turn(self, question: str) -> None:
        """处理一轮问答。

        异常在这里被兜住，避免一次失败就退出整个会话。

        ``KeyboardInterrupt`` 必须单独接住：它是 ``BaseException``，
        不会被 ``except Exception`` 捕获，会一路冒到顶层 ——
        那正是「按 Ctrl-C 喷一屏 traceback」的原因。
        语义上它中断的是**这一轮**（不是整个会话），所以处理完继续循环。
        """
        try:
            await self._agent.run(question)
        except KeyboardInterrupt:
            self._abort_turn()
        except Exception as e:  # noqa: BLE001 —— 顶层交互循环需要兜住一切
            self._console.print(f"[bold red]运行出错：{type(e).__name__}: {e}[/bold red]")

    def _abort_turn(self) -> None:
        """中断当前这一轮：丢掉半截输出、提示一行，然后回到输入框。"""
        if self._renderer is not None:
            self._renderer.abort()
        self._console.print("[dim]⏹ 已中断（Ctrl-C），可以继续提问。[/dim]")


__all__ = [
    "ChatApp",
    "SupportsRun",
    "EXIT_COMMANDS",
    "CLEAR_COMMANDS",
    "DEFAULT_PROMPT_TEXT",
]
