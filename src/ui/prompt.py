"""
**输入框**：终端里的「输入你的问题」区域。

为什么单独一个模块：
    输入框是 UI 层的事（怎么画、怎么读），但它必须和 Live 动态区协调好 —— 两者同时占用终端光标时会互相打架。

核心问题（实测踩过的坑）：
    Rich 的 ``Live`` 会在终端底部占一块动态区域，并且每 1/12 秒重画一次。
    如果在这块动态区域**之上**直接用 prompt_toolkit 读输入，
    prompt_toolkit 画出来的输入行会被 Live 的下一次重画擦掉 ——
    表现就是「输入的字符看不见，按回车才一次性出现」。

    解决办法分两层：
        1. 调用方（ChatApp）在读输入前 renderer.pause()，读完 resume()；
        2. 输入框本身在读输入期间**不启动任何 Live**，只画静态内容。

输入框的视觉结构（**内容真的在框里面**）::

    ╭─ 输入 ──────────────────────────────────────────╮
    │> 你的问题在这里                                  │
    ╰─────────────────────────────────────────────────╯

怎么做到「内容在框里」：
    关键在于**谁来画**。

    · 如果让 Rich 画边框、prompt_toolkit 画输入行 —— 两者是**两次独立渲染**，
        prompt_toolkit 不知道边框的存在，它画的内容必然落在边框**外面**
        这是早期版本的 bug：框是空的，`> hello` 出现在框下面一行）。
    · 要让文本进框，必须让**同一个渲染器**同时画边框和文本。

    所以用 prompt_toolkit 自己的布局系统：``PromptSession(show_frame=True)``
    会把主输入区包进一个边框容器，边框和输入行由同一次渲染产出，
    文本天然落在框内部，而且完整保留 prompt_toolkit 的编辑能力
    （方向键、Home/End、Ctrl-A/E、删除、粘贴、上下箭头翻历史）。

    但它自带的 ``Frame`` 有两个视觉问题，需要替换掉：
        1. 直角边框（┌ ┐ └ ┘），与 Rich 的圆角风格（╭ ╮ ╰ ╯）不一致；
        2. 标题两侧硬编码竖线 ``|``，渲染成 ``╭──| 输入 |──╮``，而 Rich 的 Panel 是 ``╭─ 输入 ──╮``（标题左对齐、无竖线）。

    因此本模块自己实现了 ``_RichFrame``，并在 ``_TitledSession`` 里
    把 prompt_toolkit 内置的边框替换成它。

两种输入实现：
    1. 交互式终端 → prompt_toolkit + 带标题的圆角边框（本模块）
    2. 非交互（管道 / CI）→ 退回标准 input()（只打印一个提示符）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.filters import to_filter
from prompt_toolkit.formatted_text import HTML, Template
from prompt_toolkit.layout.containers import (
    ConditionalContainer,
    DynamicContainer,
    HSplit,
    VSplit,
    Window,
)
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets.base import Label
from rich.console import Console

from src.ui.console import get_console, is_interactive
from src.ui.theme import Theme

# 输入行的提示符（唯一的提示，不再有长说明文字）
CARET = "> "

# 兼容旧名字：以前是一句长提示文字，现在只有一个提示符
PROMPT_TEXT = CARET

# 输入框边框的标题
BOX_TITLE = "输入"

# Rich 的圆角边框字符
_TL, _TR, _BL, _BR = "╭", "╮", "╰", "╯"
_H, _V = "─", "│"


# ---------------------------------------------------------------------------
# 边框容器
# ---------------------------------------------------------------------------


class _RichFrame:
    """Rich 风格的边框，包住任意容器。

    外观与 ``rich.panel.Panel`` 的圆角样式一致，标题左对齐::

        ╭─ 输入 ──────────────────────────────╮
        │> hello                              │
        ╰─────────────────────────────────────╯

    为什么不用 ``prompt_toolkit.widgets.base.Frame``：
        它的标题两侧写死了竖线 ``|`` → ``╭──| 输入 |──╮``，
        且边框字符是直角。自己实现 20 行就能精确控制。

    ``body`` 用 ``DynamicContainer`` 包一层，这样运行期替换内容也不需重建布局。
    """

    def __init__(self, body: Any, title: str = "", style: str = "class:frame") -> None:
        self.body = body
        self.title = title

        border = partial(Window, style="class:frame.border")

        if title:
            # ╭ ─ " 标题 " ──────── ╮   （标题左对齐，右侧横线撑满）
            top = VSplit(
                [
                    border(width=1, height=1, char=_TL),
                    border(width=1, height=1, char=_H),
                    Label(
                        lambda: Template(" {} ").format(self.title),
                        style="class:frame.label",
                        dont_extend_width=True,
                    ),
                    border(char=_H),
                    border(width=1, height=1, char=_TR),
                ],
                height=1,
            )
        else:
            top = VSplit(
                [
                    border(width=1, height=1, char=_TL),
                    border(char=_H),
                    border(width=1, height=1, char=_TR),
                ],
                height=1,
            )

        middle = VSplit(
            [
                border(width=1, char=_V),
                DynamicContainer(lambda: self.body),
                border(width=1, char=_V),
            ],
            padding=0,
        )

        bottom = VSplit(
            [
                border(width=1, height=1, char=_BL),
                border(char=_H),
                border(width=1, height=1, char=_BR),
            ],
            height=1,
        )

        self.container = HSplit([top, middle, bottom], style=style)

    # 这是一个魔法方法。prompt_toolkit 认这个暗号。只要你实现了它，它就会把你当成一个合法的 UI 组件。
    def __pt_container__(self) -> Any:
        return self.container


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------


class _TitledSession(PromptSession):
    """在 prompt_toolkit 的输入框上套一个我们自己的（带标题的）边框。

    做法：``show_frame=True`` 时 prompt_toolkit 已经把输入区包进``ConditionalContainer(content=<Frame 的内部 HSplit>)``。我们在布局建好之后把那个内部 HSplit 换成 ``_RichFrame``，并把真正的输入区（中间的``DynamicContainer``）作为它的 body —— 否则会出现**双层边框**。

    为什么在 ``_create_layout`` 里做，而不是直接传参数：
        ``PromptSession`` 没有暴露“自定义边框”的入口。``_create_layout``是唯一的钩子，且返回值是公开的 Layout 对象，改它比猴子补丁安全。

    失败容忍：任何一步不符合预期就原样返回 super() 的结果 ——
    最坏情况是没有标题的方角边框（``show_frame=True`` 的原生效果），
    输入功能不受影响。

    坑（异步改造时踩的）：边框挂在一个**读 ``self.show_frame`` 的动态条件**上，
    而 ``prompt_toolkit`` 的 ``prompt_async()`` 默认 ``show_frame=False``
    （同步的 ``prompt()`` 默认 ``None``，不会覆盖会话设置），调用时会把
    ``self.show_frame`` 改成 False —— 于是整个输入框连边框一起不渲染。
    这里的做法是把条件固定下来，并且调用处显式传 ``show_frame=True``。
    """

    frame_title: str = BOX_TITLE

    def _create_layout(self) -> Any:
        layout = super()._create_layout()
        try:
            children = list(getattr(layout.container, "children", []))
            if not children:
                return layout
            first = children[0]
            if not isinstance(first, ConditionalContainer):
                return layout

            # first.content 是 prompt_toolkit 内置 Frame 的内部 HSplit：
            #   [ 上边框行, VSplit([│, <输入区>, │]), 下边框行 ]
            frame_hsplit = first.content
            mid = frame_hsplit.children[1]
            body = mid.children[1]  # DynamicContainer(<输入区>)

            # 边框的显示条件在这里**固定**成建会话时的取值，不再用 prompt_toolkit
            # 那个动态条件（``first.filter``）。
            #
            # 为什么：动态条件读的是 ``self.show_frame``，而 ``PromptSession.prompt_async()``
            # 的 ``show_frame`` 默认值是 **False**（同步的 ``prompt()`` 默认是 ``None``），
            # 调用时会把会话的 ``self.show_frame`` 覆盖成 False。边框正挂在这个条件上，
            # 一被覆盖，**整个输入框连边框一起整块不渲染** —— 表现为终端里只剩一行
            # ``> ``，自定义圆角框凭空消失。
            frame_filter = to_filter(self.show_frame)

            children[0] = ConditionalContainer(
                content=_RichFrame(body, title=self.frame_title),
                filter=frame_filter,
                alternative_content=first.alternative_content,
            )
            layout.container = HSplit(children)
        except Exception:  # noqa: BLE001 —— 结构不符就保留原边框，不影响输入
            return layout
        return layout


# ---------------------------------------------------------------------------
# 输入框
# ---------------------------------------------------------------------------


@dataclass
class InputBox:
    """终端输入框。
    """

    console: Console | None = None
    prompt_text: str = CARET
    title: str = BOX_TITLE
    # init=False 这是 @dataclass 的专属语法。意思是：“这俩变量是我内部自己用的，你在实例化 InputBox 的时候千万不要通过参数把它们传进来”
    _console: Console = field(init=False, repr=False)
    _session: PromptSession | None = field(init=False, default=None, repr=False)

    # 魔法方法，在__init__执行之后执行的逻辑
    def __post_init__(self) -> None:
        self._console = self.console or get_console()

    # ---- 内部 ----

    def _ensure_session(self) -> PromptSession | None:
        """懒创建 prompt_toolkit 会话。

        会话要**复用**（同一个 InputBox 实例上只建一次），因为它同时持有编辑历史和剪贴板缓冲区 —— 每轮重建会丢掉历史。
        """
        if self._session is None:
            try:
                self._session = _TitledSession(
                    show_frame=True,
                    erase_when_done=True,
                    style=Style.from_dict(
                        {
                            "frame.border": Theme.PANEL_BORDER,
                            "frame.label": f"bold {Theme.PANEL_BORDER}",
                        }
                    ),
                )
                self._session.frame_title = self.title
            except Exception:  # noqa: BLE001 —— 没有可用终端时退回普通 input
                self._session = None
        return self._session

    def _render_inline(self) -> None:
        """非交互 / 简易模式：打印提示符（不换行），然后读标准输入。"""
        self._console.print(f"[{Theme.USER}]{self.prompt_text}[/{Theme.USER}]", end="")

    # ---- 对外 ----

    async def ask(self) -> str:
        """显示输入框并读一行，返回用户输入（已 strip）。

        交互模式下：圆角边框 + 标题「输入」，``>`` 提示符后直接编辑，
        敲字即时回显，回车才提交；提交后下一轮继续输入。

        异常约定：
            EOFError          —— Ctrl-D / 输入流结束
            KeyboardInterrupt —— Ctrl-C
        调用方负责捕获并优雅退出。
        """
        if not is_interactive():
            # 非交互：没有终端可画框，直接用标准输入
            self._render_inline()
            return input().strip()

        session = self._ensure_session()
        if session is None:
            # 拿不到 prompt_toolkit 会话（比如没有 tty）→ 退回标准输入
            self._render_inline()
            return input().strip()


        # ``show_frame=True`` 必须显式传：``prompt_async()`` 的默认值是 False
        # （同步的 ``prompt()`` 默认 None），不传就会把会话的 show_frame 覆盖掉，
        # 导致边框整块不渲染。
        result = await session.prompt_async(
            HTML(f"<ansicyan><b>{self.prompt_text}</b></ansicyan>"),
            show_frame=True,
        )
        return result.strip()


__all__ = ["InputBox", "PROMPT_TEXT", "CARET", "BOX_TITLE"]
