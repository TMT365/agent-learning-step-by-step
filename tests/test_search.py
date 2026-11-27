"""
search() 工具的回归测试（不联网，用假的 serpapi client）。

注意：这里的工具实现在 src/function_call/tool/tools.py，
跟老架构（单文件 ReActPlusShortMemory.py）不一样了：
  - 老代码：search("问题") 直接返回字符串
  - 现在：search(param: dict) 返回 {"query": ..., "answer": ...}，
          并且**不吞异常**（查不到 → LookupError，接口报错 → RuntimeError），
          统一由 ToolManager.execute() 翻译成 ToolError 子类。
"""
import serpapi
import pytest

from src.function_call.tool import tool_manager
from src.function_call.tool import tools as tools_module
from src.function_call.errors import ToolExecutionError


class FakeSerpClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def search(self, params):
        self.calls.append(params)
        return self.payload


def serp_results_like(payload):
    """构造 serpapi 1.x 的真实返回对象。

    serpapi.models.SerpResults 继承自 collections.UserDict：
    支持 in / [] / .get()，但 isinstance(x, dict) 是 False。
    """
    return serpapi.SerpResults(payload, client=None)


@pytest.fixture
def fake_client(monkeypatch):
    """把 _serpapi_client 换成假的，测试完全离线。"""

    def install(payload):
        client = FakeSerpClient(payload)
        monkeypatch.setattr(tools_module, "_serpapi_client", lambda: client)
        return client

    return install


def test_serpapi_results_object_is_not_rejected(fake_client):
    """回归：曾经把 isinstance(results, dict) 当成合法性判断，
    而 serpapi 1.x 返回的 SerpResults 是 UserDict（不是 dict），
    结果合法的返回被挡在门外，报"返回了非预期的结果类型 SerpResults"。"""
    fake_client(serp_results_like({"answer_box": {"answer": "42"}}))

    assert tools_module.search({"query": "问题"})["answer"] == "42"


def test_serpapi_results_object_falls_back_to_organic(fake_client):
    """同样的对象，走 organic_results 兜底也要正常。"""
    fake_client(serp_results_like({
        "organic_results": [
            {"title": "标题一", "snippet": "摘要一"},
            {"title": "标题二", "snippet": "摘要二"},
        ],
    }))

    answer = tools_module.search({"query": "问题"})["answer"]

    assert "标题一" in answer and "摘要二" in answer


def test_answer_box_list_of_dicts_is_supported(fake_client):
    """BUG: SerpAPI 的 answer_box_list 通常是 list[dict]，
    "\\n".join(list[dict]) 会抛 TypeError，被 except 吞掉变成一句无用的报错。"""
    fake_client({"answer_box_list": [{"answer": "42"}, {"answer": "43"}]})

    assert tools_module.search({"query": "问题"})["answer"] == "42\n43"


def test_api_error_is_reported(fake_client):
    """BUG: 没有检查 results["error"]，配额/限流错误会被当成"没搜到"。"""
    fake_client({"error": "Your account has run out of searches."})

    with pytest.raises(RuntimeError, match="Your account has run out of searches."):
        tools_module.search({"query": "问题"})


def test_organic_results_are_used_as_fallback(fake_client):
    fake_client({
        "organic_results": [
            {"title": "标题一", "snippet": "摘要一"},
            {"title": "标题二", "snippet": "摘要二"},
        ],
    })

    answer = tools_module.search({"query": "问题"})["answer"]

    assert "标题一" in answer and "摘要二" in answer


def test_no_result_message(fake_client):
    """查不到结果时抛 LookupError（不吞异常），由 execute() 翻译成 ToolExecutionError。"""
    fake_client({})

    with pytest.raises(LookupError, match="没有找到"):
        tools_module.search({"query": "问题"})


def test_search_is_registered_with_required_query():
    """工具必须真的注册进 ToolManager，否则 agent 根本调不到它。"""
    definition = tool_manager.get_tool("search")

    assert definition is not None
    schema = tool_manager.get_arguments("search").model_json_schema()
    assert schema["required"] == ["query"]
    assert schema["properties"]["query"]["type"] == "string"


def test_execute_wraps_search_failure_into_tool_error(fake_client):
    """工具内部的异常不能直接冒到 agent 层，必须翻译成 ToolError，
    否则 agent 只能笼统地知道"失败了"，不知道该改什么。"""
    fake_client({"error": "quota exceeded"})

    with pytest.raises(ToolExecutionError) as excinfo:
        tool_manager.execute("search", {"query": "问题"})

    assert excinfo.value.kind == "tool_execution_failed"
    assert "quota exceeded" in str(excinfo.value)


def test_execute_returns_json_without_double_encoding(fake_client):
    """execute() 统一序列化；str 类型原样透传，其它走 json.dumps。"""
    fake_client({"answer_box": {"answer": "42"}})

    result = tool_manager.execute("search", {"query": "问题"})

    # 是一段 JSON 文本，而且只编了一层
    assert result.startswith("{") and result.endswith("}")
    assert '"answer": "42"' in result
