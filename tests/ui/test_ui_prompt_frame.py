"""输入框边框在异步模式下的回归测试。

背景（踩过的坑）：
    ``prompt_toolkit`` 的 ``PromptSession.prompt_async()`` 有一个 ``show_frame`` 参数，
    默认值是 **False**；而同步的 ``prompt()`` 默认是 ``None``（表示「不覆盖会话设置」）。
    调用 ``prompt_async()`` 时它会直接把会话的 ``self.show_frame`` 覆盖成 False。

    边框容器恰好挂在一个读 ``self.show_frame`` 的动态条件上，于是
    **整个输入框连边框一起整块不渲染** —— 终端里只剩一行 ``> ``，
    回车之后才看到内容。表现成「加了 async 之后输入框不画了」。

这两个测试把「异步改造之后边框仍然渲染」钉死：
    1. 边框的显示条件在建布局时就固定下来，之后被 ``show_frame=False`` 覆盖也不受影响；
    2. 调用 ``prompt_async()`` 时显式传 ``show_frame=True``，不靠默认值。
"""
from __future__ import annotations

from typing import Any

from src.ui import prompt as prompt_module
from src.ui.prompt import InputBox, _TitledSession


class _FakeSession:
    """只记录参数的假会话。"""

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    async def prompt_async(self, *args: Any, **kwargs: Any) -> str:
        self.kwargs.update(kwargs)
        return "  hello  "


def _frame_container(session: Any) -> Any:
    """取布局里的第一个容器（就是包着输入区的边框容器）。"""
    return session.layout.container.children[0]


class TestAsyncKeepsFrame:
    def test_show_frame被覆盖之后边框仍然渲染(self):
        session = _TitledSession(show_frame=True)
        container = _frame_container(session)

        # 建好时边框是开的
        assert container.filter() is True

        # 模拟 prompt_async() 的覆盖行为：把会话的 show_frame 改成 False
        session.show_frame = False

        # 边框条件必须仍然成立，否则整个输入框连边框一起消失
        assert container.filter() is True

    async def test_ask显式传show_frame(self, monkeypatch):
        """不依赖 prompt_toolkit 的默认值 —— 显式传 show_frame=True。"""
        monkeypatch.setattr(prompt_module, "is_interactive", lambda: True)
        fake = _FakeSession()
        box = InputBox()
        monkeypatch.setattr(box, "_ensure_session", lambda: fake)

        assert await box.ask() == "hello"
        assert fake.kwargs.get("show_frame") is True
