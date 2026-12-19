"""
Agent 层的工具调用链路测试（上一轮 tools 改造的回归网）。

覆盖三块：
    1. description 清洗：docstring 里的 '----' 分隔行不能进 description
    2. 载荷解码：ReAct 文本模式下裸字符串参数怎么落到第一个必填参数
    3. 错误分类：工具名错 / 参数错 / 工具挂了 / JSON 不合法，回喂给模型的 JSON 必须能区分
"""
import json

import pytest

from src.agent.fun_call import FunctionCall
from src.agent.react import ReActAgent
from src.tools.argument import Args, Field, ParamType
from src.tools.errors import (
    InvalidArgumentsError,
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
)
from src.tools.tool import tool_manager


@pytest.fixture
def stub_tool():
    """注册一个测试用工具，用完摘掉（ToolManager 是全局单例）。"""
    created = []

    def _register(func, arguments=None, name=None):
        name = name or func.__name__
        arguments = arguments or Args(q=Field(ParamType.STR, "关键词", req=True))
        tool_manager.register_tool(arguments)(func)
        created.append(name)
        return name

    yield _register

    for name in created:
        tool_manager.unregister(name)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    """造一个不联网的 FunctionCall 实例。

    长期记忆按 cwd 落盘 → 切到临时目录，别污染仓库。
    """
    monkeypatch.chdir(tmp_path)

    class DummyLLM:
        def think_stream(self, chat_history, temperature=0, on_retry=None):
            return iter(())

    return FunctionCall(DummyLLM())


# ------------------------------------------------------------------
# 1. description 清洗
# ------------------------------------------------------------------
def test_description_drops_separator_line_and_args_section(stub_tool):
    """docstring 里的 '----' 和 Args: 之后的内容都不该进 description。

    description 是要交给模型看的，塞一堆噪声只会让模型更可能选错工具。
    """

    @stub_tool
    def stub_with_separator(param):
        """第一行说明。
        第二行说明。
        ----
        Args:
            param (dict): 参数说明
        """
        return {}

    definition = json.loads(tool_manager.to_json("stub_with_separator"))
    description = definition["function"]["description"]

    assert "----" not in description
    assert "Args:" not in description
    assert "参数说明" not in description
    assert description == "第一行说明。\n第二行说明。"


def test_description_keeps_plain_multiline_text(stub_tool):
    """没有分隔符时，描述原样保留（只是去掉首尾空白）。"""

    @stub_tool
    def stub_plain(param):
        """只有说明，没有参数段。
        """
        return {}

    definition = json.loads(tool_manager.to_json("stub_plain"))

    assert definition["function"]["description"] == "只有说明，没有参数段。"


# ------------------------------------------------------------------
# 2. 载荷解码
# ------------------------------------------------------------------
def test_decode_tool_args_accepts_json_object(stub_tool):
    @stub_tool
    def stub_decode(param):
        """说明"""
        return {}

    payload = ReActAgent._decode_tool_args("stub_decode", '{"q": "北京"}')

    assert payload == {"q": "北京"}


def test_decode_tool_args_maps_bare_string_to_first_required_param(stub_tool):
    """模型经常写成 get_weather[Beijing]，以前这里直接 json.loads 会炸掉整轮对话。"""

    @stub_tool
    def stub_decode(param):
        """说明"""
        return {}

    payload = ReActAgent._decode_tool_args("stub_decode", "北京")

    assert payload == {"q": "北京"}


def test_decode_tool_args_accepts_quoted_bare_string(stub_tool):
    @stub_tool
    def stub_decode(param):
        """说明"""
        return {}

    payload = ReActAgent._decode_tool_args("stub_decode", '"北京"')

    assert payload == {"q": "北京"}


def test_decode_tool_args_rejects_invalid_json(stub_tool):
    @stub_tool
    def stub_decode(param):
        """说明"""
        return {}

    with pytest.raises(ValueError):
        ReActAgent._decode_tool_args("stub_decode", "{不是 json")


def test_decode_tool_args_rejects_unknown_tool(stub_tool):
    with pytest.raises(ValueError, match="未找到工具"):
        ReActAgent._decode_tool_args("根本没有这个工具", "北京")


# ------------------------------------------------------------------
# 3. 错误分类
# ------------------------------------------------------------------
def _error_type(answer: str) -> str:
    return json.loads(answer)["error"]["type"]


async def test_invoke_tool_reports_tool_not_found(agent):
    answer, ok = await agent._invoke_tool("根本不存在的工具", "{}")

    assert ok is False
    assert _error_type(answer) == "tool_not_found"
    assert "可用工具" in answer


async def test_invoke_tool_reports_invalid_arguments(agent, stub_tool):
    @stub_tool
    def stub_args(param):
        """说明"""
        return {}

    answer, ok = await agent._invoke_tool("stub_args", '{"wrong": 1}')

    assert ok is False
    assert _error_type(answer) == "invalid_arguments"


async def test_invoke_tool_reports_tool_execution_failed(agent, stub_tool):
    @stub_tool
    def stub_boom(param):
        """说明"""
        raise RuntimeError("接口挂了")

    answer, ok = await agent._invoke_tool("stub_boom", '{"q": "x"}')

    assert ok is False
    assert _error_type(answer) == "tool_execution_failed"
    assert "接口挂了" in answer


async def test_invoke_tool_reports_invalid_json(agent):
    answer, ok = await agent._invoke_tool("search", "{不是 json")

    assert ok is False
    assert _error_type(answer) == "invalid_json"


async def test_invoke_tool_returns_plain_json_on_success(agent, stub_tool):
    """成功时返回的是工具结果 JSON，**不是** error 结构，也不能双重编码。"""

    @stub_tool
    def stub_ok(param):
        """说明"""
        return {"value": param["q"]}

    answer, ok = await agent._invoke_tool("stub_ok", '{"q": "北京"}')

    print(answer)

    assert ok is True
    assert json.loads(answer) == {"value": "北京"}
    # 只编了一层：里面不会再出现转义后的引号
    assert '\\"' not in answer


# ------------------------------------------------------------------
# 4. 工具层细节
# ------------------------------------------------------------------
def test_invalid_arguments_error_is_also_value_error():
    """兼容性：老的代码用 pytest.raises(ValueError) 抓参数错误，不能因为重构就崩。"""
    assert issubclass(InvalidArgumentsError, ValueError)
    assert issubclass(InvalidArgumentsError, ToolError)


async def test_execute_rejects_non_dict_arguments(stub_tool):
    @stub_tool
    def stub_non_dict(param):
        """说明"""
        return {}

    with pytest.raises(InvalidArgumentsError, match="必须是 JSON 对象"):
        await tool_manager.execute("stub_non_dict", ["不是字典"])


async def test_unregistered_tool_raises_tool_not_found(stub_tool):
    @stub_tool
    def stub_temp(param):
        """说明"""
        return {}

    assert tool_manager.unregister("stub_temp") is True

    with pytest.raises(ToolNotFoundError):
        await tool_manager.execute("stub_temp", {"q": "x"})


def test_to_json_passes_string_through_without_double_encoding():
    """str 原样透传：工具自己返回 JSON 文本时，不能再编一层。"""
    assert tool_manager._to_json('{"a": 1}') == '{"a": 1}'
    assert tool_manager._to_json({"a": 1}) == '{"a": 1}'


def test_error_kinds_are_stable():
    """kind 是给模型看的契约，改名等于改协议，别随手改。"""
    assert ToolError.kind == "tool_error"
    assert ToolNotFoundError.kind == "tool_not_found"
    assert InvalidArgumentsError.kind == "invalid_arguments"
    assert ToolExecutionError.kind == "tool_execution_failed"


# ------------------------------------------------------------------
# 5. schema 与实现的一致性（出厂检验）
# ------------------------------------------------------------------
def test_geo_tool_schema_matches_documentation():
    """地理工具：name 必填，count/format/language 可选。"""
    schema = tool_manager.get_arguments("get_latitude_and_longitude").model_json_schema()

    assert schema["required"] == ["name"]
    assert set(schema["properties"]) == {"name", "count", "format", "language"}


def test_weather_tool_schema_matches_documentation():
    """天气工具：经纬度是数组，current 是数组且元素有 enum。"""
    schema = tool_manager.get_arguments("get_weather").model_json_schema()

    assert set(schema["required"]) == {"latitude", "longitude", "current"}
    assert schema["properties"]["latitude"]["type"] == "array"
    assert schema["properties"]["latitude"]["items"]["type"] == "number"
    assert schema["properties"]["current"]["items"]["enum"]


def test_search_tool_schema_matches_documentation():
    """搜索工具：query 必填，num 可选。"""
    schema = tool_manager.get_arguments("search").model_json_schema()

    assert schema["required"] == ["query"]
    assert schema["properties"]["num"]["type"] == "integer"


def test_all_registered_tools_have_a_description():
    """没有 description 的工具等于没告诉模型它能干什么。"""
    for definition in tool_manager.openai_tools:
        assert definition["function"]["description"], definition["function"]["name"]
