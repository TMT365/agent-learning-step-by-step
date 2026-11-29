"""
**CLI 层**：应用入口与组合根。

这里是唯一同时认识「业务层（agent / llm）」和「展示层（ui）」的地方，
所有具体的实现选择都在这一层做完（依赖注入）。

层次关系（从外到内）：

    src/cli/          ← 组合根：组装 agent + renderer
    src/agent/        ← 业务逻辑：只认识 src.core.events
    src/ui/           ← 展示逻辑：只认识 src.core.events
    src/core/events.py ← 契约：纯数据，零依赖
"""
from .app import ChatApp

__all__ = ["ChatApp"]
