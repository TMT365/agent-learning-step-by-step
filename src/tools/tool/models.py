import json,re
from typing import Any, Callable, Generator, Iterable, Iterator
from src.tools.argument.models import Arguments
from src.tools.errors import (
    InvalidArgumentsError,
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
)
import inspect, asyncio

block_markers = re.compile(r"^(Args|Arguments|Parameters|Returns|Yields|Raises|Examples?|Note|Notes|:param|:return):",re.IGNORECASE)

# 分隔符：单独一行、只由 3 个以上横线组成。写在 Args:/Returns: 之前，用来标记
# "描述到此为止"，这一行本身（以及它后面的空白）不会进入 tool description。
separator_re = re.compile(r"^-{3,}$")

class ToolManager:
    """
    一个工具执行器，负责管理和执行工具。
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        # 1. 这个是给 OpenAI 的
        self._tool_index: dict[str, dict[str, Any]] = {}
        self._func_index: dict[str, Callable | None] = {}
        self._argument_index: dict[str, Arguments] = {}

    @staticmethod
    def _clean_description(description_lines: list[str]) -> str:
        """清洗 description。

        规则：丢掉**末尾**的分隔符行（单独一行的 '----'）和它周围的空白行。

        为什么只丢末尾：docstring 里常见的写法是
            一段描述
            ----
            Args:
                ...
        '----' 出现在 Args: 之前，如果不丢掉，它就会混进 description 里，
        而 description 是要交给模型看的，多余的分隔符只是噪声。
        """
        lines = list(description_lines)
        while lines:
            tail = lines[-1].strip()
            if not tail or separator_re.match(tail):
                lines.pop()
                continue
            break
        return "\n".join(lines).strip()

    def register_tool(self, arguments: Arguments) -> Callable :

        def decorator(func: Callable) -> Callable:
            name = func.__name__
            doc = func.__doc__ if func.__doc__ is not None else ""
            doc_cleaned = inspect.cleandoc(doc)

            # 策略：按行遍历，遇到常见的块标记就截断
            # 用正则匹配行首的这些关键字（忽略大小写）

            description_lines = []
            for line in doc_cleaned.split("\n"):
                if block_markers.match(line.strip()):
                    break  # 遇到了 Args: 等，直接停止收集
                description_lines.append(line)

            # 没有 docstring（doc_cleaned 为空）时，"".split("\n") 仍会得到 [""]，
            # 所以不能靠 description_lines 是否为空来判断，必须看真正的内容。
            if not doc_cleaned.strip() or not any(line.strip() for line in description_lines):
                # 策略一：直接抛出异常（推荐，强制团队规范）
                raise ValueError(
                    f"Function '{name}' must have a docstring. "
                    "The docstring is used as the 'description' for OpenAI Function Calling."
                )

            description = self._clean_description(description_lines)

            define = {
                "type" : "function",
                "function" : {
                    "name": name,
                    "description": description,
                    "parameters": arguments.model_json_schema(),
                    "strict": False  # True 会强制要求可选参数也要上传，会使用 null 占位
                }
            }

            self._tool_index[name] = define
            self._func_index[name] = func
            self._argument_index[name] = arguments

            return func
        return decorator

    @property
    def openai_tools(self) -> list[dict[str, Any]] :
        return list(self._tool_index.values())

    def get_tool(self, name: str) -> Callable | None:
        return self._func_index.get(name)

    def get_arguments(self, name: str) -> Arguments | None:
        """拿到某个工具的 Arguments 实例。

        text（ReAct）模式要用它把裸字符串载荷映射到第一个必填参数，
        没有这个出口，协议层就没法自己解码载荷。
        """
        return self._argument_index.get(name)

    def unregister(self, name: str) -> bool:
        """从注册表里卸掉一个工具（测试隔离用）。"""
        removed = name in self._tool_index
        self._tool_index.pop(name, None)
        self._func_index.pop(name, None)
        self._argument_index.pop(name, None)
        return removed

    @staticmethod
    def _to_json(result: Any) -> str:
        """统一序列化出口。

        约定：工具函数返回**原生对象**（dict / list / 数字），
        序列化统一在这里做，避免"工具内部 dumps 一次、agent 层再 dumps 一次"
        造成的双重编码（模型会看到 JSON 的 JSON）。
        """
        if isinstance(result, str):
            # 已经是 JSON 文本 → 原样透传，不再编码
            return result
        return json.dumps(result, ensure_ascii=False, default=str)

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """执行工具。

        返回值：一段 JSON 文本。
        失败时一律抛 ToolError 的子类，让调用方能区分
        「工具名错了 / 参数错了 / 工具自己挂了」。
        """
        func = self._func_index.get(name)
        if func is None:
            raise ToolNotFoundError(name, list(self._tool_index.keys()))

        if not isinstance(arguments, dict):
            raise InvalidArgumentsError("工具参数必须是 JSON 对象")

        argument_schema = self._argument_index.get(name)
        if argument_schema is None:
            raise ToolNotFoundError(name, list(self._tool_index.keys()))

        # ① 参数校验失败 = 模型写错了 → 让它改
        try:
            validated : dict[str, Any] = argument_schema.validate(arguments)
        except (TypeError, ValueError) as e:
            raise InvalidArgumentsError(f"参数不合法: {e}", cause=e) from e

        # ② 工具本体执行失败 = 工具/网络自己的问题
        try:
            if inspect.iscoroutinefunction(func):
                result = await func(validated)
            else:
                result = await asyncio.to_thread(func,validated)
        except ToolError:
            raise
        except Exception as e:
            raise ToolExecutionError(
                f"工具执行失败: {type(e).__name__}: {e}", cause=e
            ) from e

        return self._to_json(result)

    def to_json(self,name : str = "") -> str :
        if not name:
            return json.dumps(self.openai_tools,indent=2,ensure_ascii=False)
        else:
            return json.dumps(self._tool_index.get(name,"Not Found"),indent=2,ensure_ascii=False)


# 模块级单例：工具装饰器用这个实例注册，agent 与测试共享同一份注册表
tool_manager = ToolManager()
