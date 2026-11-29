"""
**契约层**：Agent 业务层与 UI 展示层之间的唯一约定。

见 :mod:`src.core.events` 的模块文档。
"""
from .events import (
    AgentEvent,
    EventType,
    META_ARGUMENTS,
    META_DURATION_MS,
    META_ERROR_KIND,
    META_MODEL,
    META_OK,
    META_STEP,
    META_TITLE,
    META_TOOL_NAME,
)

__all__ = [
    "AgentEvent",
    "EventType",
    "META_ARGUMENTS",
    "META_DURATION_MS",
    "META_ERROR_KIND",
    "META_MODEL",
    "META_OK",
    "META_STEP",
    "META_TITLE",
    "META_TOOL_NAME",
]
