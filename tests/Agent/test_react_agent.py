"""
ReActAgent 的回归测试：失败计数、直接回答兜底、错误 Observation 格式、长期记忆接线。

⚠️ 架构已经变了：
    - ReActAgent 现在直接用全局的 tool_manager，不再接收 tool_executor 参数
    - 工具注册走 ToolManager.register_tool(Args 实例) 装饰器
    - 长期记忆落在**当前工作目录**下的 memory/memory.json，
    所以测试里用 monkeypatch.chdir(tmp_path) 把它隔离到临时目录
"""
import pytest

from src.agent import ReActAgent
from src.tools.argument import Args, Field, ParamType
from src.tools.tool import tool_manager


class FakeLLM:
    """按脚本逐次返回内容的假 LLM，scripts 里的每个元素是一次调用返回的 chunk 列表。"""

    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = 0
        self.thinking_content = ""
        self.final_content = ""

    def think_stream(self, chat_history, temperature=0, tools_call_option: bool = False, on_retry=None):
        index = min(self.calls, len(self.scripts) - 1)
        self.calls += 1
        for piece in self.scripts[index]:
            yield piece


@pytest.fixture
def search_tool():
    """往全局 tool_manager 里注册一个测试用的搜索工具，测试结束后摘掉。

    ToolManager 是单例，不摘掉会污染其它测试（比如工具列表 schema 会多一项）。
    """
    arguments = Args(q=Field(ParamType.STR, "关键词", req=True))

    @tool_manager.register_tool(arguments)
    def Search(param: dict):
        """搜索工具，用于测试。"""
        return {"result": f"搜索结果:{param['q']}"}

    yield "Search"

    tool_manager.unregister("Search")


def make_agent(scripts, tmp_path, monkeypatch, **kwargs):
    # 长期记忆按 cwd 落盘 → 切到临时目录，避免污染仓库
    monkeypatch.chdir(tmp_path)
    kwargs.setdefault("max_steps", 30)
    kwargs.setdefault("max_retry_count", 3)
    return ReActAgent(FakeLLM(scripts), **kwargs)


BAD = ["Thought: 我只是想了想，没有给出 Action\n"]
GOOD = ["Thought: 我要搜索\n", "Action: Search[关键词]\n"]
FINISH = ["Thought: 我知道了\n", "Action: Finish[最终答案]\n"]


async def test_finish_returns_the_answer(tmp_path, monkeypatch):
    agent = make_agent([FINISH], tmp_path, monkeypatch)
    assert await agent.run("问题") == "最终答案"


async def test_tool_call_then_finish(tmp_path, monkeypatch, search_tool):
    agent = make_agent([GOOD, FINISH], tmp_path, monkeypatch)
    assert await agent.run("问题") == "最终答案"


async def test_tool_call_writes_observation_into_context(tmp_path, monkeypatch, search_tool):
    """工具调用后，Observation 必须写进上下文，且是**合法的 JSON**（不是双重编码）。"""
    import json

    agent = make_agent([GOOD, FINISH], tmp_path, monkeypatch)
    await agent.run("问题")

    observations = [
        m["content"] for m in agent._context.context if "搜索结果" in str(m.get("content", ""))
    ]

    assert observations, "应该往上下文里写一条 Observation"
    # Observation 的内容是 "Observation: <JSON>"，去掉前缀再解析
    payload = json.loads(observations[0].split("Observation:", 1)[1].strip())
    assert payload["result"] == "搜索结果:关键词"


async def test_failure_counter_resets_after_each_success(tmp_path, monkeypatch, search_tool):
    """BUG: failure_count 整场累计，成功后不归零 —— 整场只允许 3 次失误，
    第 4 次（哪怕不连续）就直接终止流程。"""
    scripts = []
    for _ in range(4):
        scripts.append(BAD)
        scripts.append(GOOD)
    scripts.append(FINISH)

    agent = make_agent(scripts, tmp_path, monkeypatch)

    assert await agent.run("问题") == "最终答案"


async def test_model_can_answer_directly_without_action(tmp_path, monkeypatch):
    """BUG: 模型直接回答（没有 Action 行）被判成格式错误，重试到超限后返回 ""，答案全丢。"""
    agent = make_agent([["Thought: 我不需要工具\n答案是 42。"]], tmp_path, monkeypatch)

    assert await agent.run("问题") == "答案是 42。"


async def test_model_can_answer_without_thought_at_all(tmp_path, monkeypatch):
    agent = make_agent([["答案就是 42。"]], tmp_path, monkeypatch)

    assert await agent.run("问题") == "答案就是 42。"


async def test_error_observation_uses_observation_error_prefix(tmp_path, monkeypatch):
    """BUG: 提示词要求 "Observation: ERROR" 开头，代码实际发的是 "ERROR 警告:..."。"""
    agent = make_agent([BAD, FINISH], tmp_path, monkeypatch)
    await agent.run("问题")

    errors = [
        m["content"] for m in agent._context.context
        if m["role"] == "user" and "ERROR" in m["content"]
    ]

    assert errors, "应该往上下文里写一条错误 Observation"
    assert all(e.startswith("Observation: ERROR") for e in errors)


async def test_long_term_memory_is_saved_and_reloaded(tmp_path, monkeypatch):
    """BUG: 长期记忆是死代码 —— 建了 _long_memory 从来不存不读，
    而提示词却命令模型"完美记住之前发生过的所有事情"。"""
    agent1 = make_agent([FINISH], tmp_path, monkeypatch)
    assert await agent1.run("第一个问题") == "最终答案"

    agent2 = make_agent([FINISH], tmp_path, monkeypatch)
    assert await agent2.run("第二个问题") == "最终答案"

    system_text = "\n".join(
        m["content"] for m in agent2._context.context if m["role"] == "system"
    )
    assert "第一个问题" in system_text
    assert "最终答案" in system_text


async def test_long_term_memory_file_is_created(tmp_path, monkeypatch):
    agent = make_agent([FINISH], tmp_path, monkeypatch)
    await agent.run("问题")

    saved = tmp_path / "memory" / "memory.json"
    assert saved.exists()
