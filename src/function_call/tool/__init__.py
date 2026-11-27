# 导入 tools 模块以触发 @tool_manager.register_tool 装饰器，
# 保证"谁 import 工具包，注册表就是全的"——否则工具列表是空的。
from . import tools  # noqa: F401

from .models import tool_manager, ToolManager

# 错误分类对外暴露，agent 层可以直接 from src.function_call.tool import ToolError
from ..errors import (
    ToolError,
    ToolNotFoundError,
    InvalidArgumentsError,
    ToolExecutionError,
)

__all__ = [
    "tool_manager",
    "ToolManager",
    "tools",
    "ToolError",
    "ToolNotFoundError",
    "InvalidArgumentsError",
    "ToolExecutionError",
]
