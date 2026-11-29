"""
**UI 展示层**：把 Agent 的事件流变成好看的终端界面。

分层规则（不要违反）：
    - 本包**绝不** import src.agent / src.llm / src.function_call；
    - 本包只依赖 src.core.events（契约层）加上具体的 UI 库；
    - 业务层（src/agent）只依赖 src.core.events，不依赖本包的任何具体实现。

可用的实现：
    RichRenderer     —— 默认，基于 rich（项目已装）
    TextualRenderer  —— 可选，需要 `conda install textual`，本期未提供

要接入新的 UI 库，实现 Renderer 接口即可，上层无感知。
"""

from .renderer import NullRenderer, RecordingRenderer, Renderer
from .theme import Theme

__all__ = [
    "Renderer",
    "NullRenderer",
    "RecordingRenderer",
    "Theme",
    "RichRenderer",
]


def __getattr__(name: str):
    """惰性导出 RichRenderer。

    这样 ``import src.ui`` 不会连带 import rich —— 对不需要 UI 的调用方
    （比如只想用 agent 当库）更友好。
    """
    if name == "RichRenderer":
        from .rich_renderer import RichRenderer as _RichRenderer

        return _RichRenderer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
