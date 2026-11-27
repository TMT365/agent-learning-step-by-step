"""
工具层错误分类。

模型犯的错（工具名写错、参数不合法）和工具自己的错（网络挂了、查无此人）
必须分开措辞，模型才知道下一次该改哪一头：

    - tool_not_found        → 模型写了不存在的工具名，应该换个名字
    - invalid_arguments    → 模型参数写错了，应该改参数
    - tool_execution_failed→ 工具/网络自己的问题，重试或换策略

上层（agent 层）捕获 ToolError 后，统一按 {"error": {"type": ..., "message": ...}}
的 JSON 结构回喂给模型。
"""


class ToolError(Exception):
    """所有工具层错误的基类。"""

    kind: str = "tool_error"


class ToolNotFoundError(ToolError):
    """调用了注册表里不存在的工具。"""

    kind = "tool_not_found"

    def __init__(self, name: str, available: list[str]):
        self.name = name
        self.available = list(available)
        super().__init__(
            f"未找到名为 '{name}' 的工具。可用工具: {', '.join(self.available) or '(无)'}"
        )


class InvalidArgumentsError(ToolError, ValueError):
    """工具参数没有通过 schema 校验（模型写错了参数）。

    同时继承 ValueError：schema 校验本身抛的就是 ValueError，
    这样"以前写 pytest.raises(ValueError) 的代码"不会被这次重构打断。
    """

    kind = "invalid_arguments"

    def __init__(self, message: str, cause: Exception | None = None):
        self.cause = cause
        super().__init__(message)


class ToolExecutionError(ToolError):
    """工具本体执行失败（网络异常、第三方服务报错等）。"""

    kind = "tool_execution_failed"

    def __init__(self, message: str, cause: Exception | None = None):
        self.cause = cause
        super().__init__(message)


__all__ = [
    "ToolError",
    "ToolNotFoundError",
    "InvalidArgumentsError",
    "ToolExecutionError",
]
