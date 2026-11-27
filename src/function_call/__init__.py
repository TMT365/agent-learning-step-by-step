"""
function_call 层：手写的 OpenAI Function Calling 工具体系。

对外入口：
  - tool_manager : 工具注册表（单例），负责注册 / 生成 schema / 执行
  - ToolError 系列: 工具层错误分类，agent 层据此结构化回喂给模型
"""

from .errors import (
    ToolError,
    ToolNotFoundError,
    InvalidArgumentsError,
    ToolExecutionError,
)

__all__ = [
    "ToolError",
    "ToolNotFoundError",
    "InvalidArgumentsError",
    "ToolExecutionError",
]
