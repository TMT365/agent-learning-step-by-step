"""
**Console 单例**：整个进程共用一个 Rich Console。

为什么要单例：
    - Rich 的 Console 内部缓存了终端尺寸、样式解析结果，多个实例会重复开销；
    - Live（原地刷新的动态区域）要求渲染目标唯一，多 Console 会互相抢终端；
    - 非 TTY 降级策略需要在**一个**地方判断，���散在各处会判断不一致。

``get_console()`` 在非 TTY 环境（管道、CI、重定向到文件）会自动降级：
Rich 本身在 ``file`` 不是终端时就不会输出 ANSI 转义序列，
但我们额外禁用了 ``Live``，避免动态区域在日志文件里写出一堆控制字符。
"""
from __future__ import annotations

import os
import sys

from rich.console import Console

_console: Console | None = None


def get_console() -> Console:
    """返回进程级共享的 Console（首次调用时创建）。"""
    global _console
    if _console is None:
        _console = _create_console()
    return _console


def _create_console() -> Console:
    # NO_COLOR 是 https://no-color.org 约定：设了它就完全不要颜色
    no_color = bool(os.environ.get("NO_COLOR"))
    # FORCE_COLOR 是反向开关（CI 里强制上色）
    force_color = bool(os.environ.get("FORCE_COLOR"))

    return Console(
        # 不自动换行关闭：中文 + 长 JSON 场景下手动换行更好读
        soft_wrap=False,
        # stderr 上没有颜色；stdout 被重定向时同样降级
        no_color=no_color,
        force_terminal=force_color or None,
        highlight=False,
        legacy_windows=False,
        width=None,
        # 允许在非 TTY 时仍能正常 print（Rich 默认行为）
        stderr=False,
    )


def is_interactive() -> bool:
    """当前是不是可以交互的终端。

    非交互时：禁用 Live（动态原地刷新），关掉动画，把每条事件直接打印出去。
    这样 ``python -m src.cli.react_app > log.txt`` 得到的是干净的行式日志，
    而不是一堆 ANSI 控制字符。
    """
    console = get_console()
    if not console.is_terminal:
        return False
    # stdin 不是 tty（比如被管道接住）时也不能读交互输入
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


__all__ = ["get_console", "is_interactive"]
