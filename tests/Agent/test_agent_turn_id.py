"""
回归测试：turn_id 的语义 —— 「用户发起的第几轮询问」。

⚠️ 背景（这是一个**上线即坏**的 bug）：
    Agent._turn_count 以前初始化成 1，而且**从来不自增**。
    于是短期记忆里永远只有 {0: system, 1: 第一轮} 两个轮次，
    Memory._truncate_history 里的 ``len(self._context_dict) <= 2`` 永远命中，
    截断逻辑从来没真正删过任何东西 —— 上下文会一直涨到 API 报 400。

    修法：_turn_count 初始为 0，每次 run() 开头 +1，
    于是 turn_id 正好等于「这是用户的第几次提问」。
"""
import httpx
import pytest
from openai import APIConnectionError

from src.agent import ReActAgent, FunctionCall
from src.llm import LLM
from src.memory import Memory


FINISH_TEXT = "Thought: 我知道了\nAction: Finish[最终答案]\n"
PLAIN_ANSWER = "这是答案"


class _Delta:
    def __init__(self, content: str) -> None:
        self.content = content
        self.tool_calls = None


class _Choice:
    def __init__(self, content: str) -> None:
        self.delta = _Delta(content)


class _Chunk:
    def __init__(self, content: str) -> None:
        self.choices = [_Choice(content)]


class _FakeClient:
    """按剧本返回流的假传输层（只替换 openai client，LLM 本体是真的）。"""

    def __init__(self, scripts) -> None:
        self.scripts = list(scripts)
        self.calls = 0

    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, **kwargs):
        self.calls += 1
        script = self.scripts[min(self.calls - 1, len(self.scripts) - 1)]
        if isinstance(script, BaseException):
            raise script
        return script


def _make_llm(monkeypatch) -> LLM:
    monkeypatch.setattr("src.llm.llm.time.sleep", lambda *_a, **_k: None)
    return LLM(model="test-model", api_key="test-key", base_url="http://127.0.0.1:1/v1")


async def test_react_agent_turn_count_grows_with_each_question(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    llm = _make_llm(monkeypatch)
    llm.client = _FakeClient([[_Chunk(FINISH_TEXT)]])
    agent = ReActAgent(llm, max_steps=5)

    assert agent._turn_count == 0, "0 是 system prompt 的位置，不算一轮"

    await agent.run("问题一")
    assert agent._turn_count == 1
    await agent.run("问题二")
    assert agent._turn_count == 2

    # 短期记忆里：0=system，1=第一轮，2=第二轮
    assert sorted(agent._context._context_dict.keys()) == [0, 1, 2]
    assert agent._context._context_dict[1]["message"][0]["content"] == "问题一"
    assert agent._context._context_dict[2]["message"][0]["content"] == "问题二"


async def test_function_call_agent_turn_count_grows_with_each_question(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    llm = _make_llm(monkeypatch)
    llm.client = _FakeClient([[_Chunk(PLAIN_ANSWER)]])
    agent = FunctionCall(llm, max_steps=5)

    assert agent._turn_count == 0
    await agent.run("问题一")
    await agent.run("问题二")

    assert agent._turn_count == 2
    assert sorted(agent._context._context_dict.keys()) == [0, 1, 2]


async def test_clear_resets_turn_count(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    llm = _make_llm(monkeypatch)
    llm.client = _FakeClient([[_Chunk(FINISH_TEXT)]])
    agent = ReActAgent(llm, max_steps=5)

    await agent.run("问题一")
    agent.clear()

    assert agent._turn_count == 0
    assert list(agent._context._context_dict.keys()) == [0]


async def test_over_capacity_context_actually_drops_old_turns(monkeypatch, tmp_path):
    """P0-1 真正修好之后的表现：轮次多了，旧的轮次会被丢掉。

    修之前 _turn_count 不自增 → 永远只有一轮 → 永远不触发截断 → 上下文无限涨。
    """
    monkeypatch.chdir(tmp_path)
    llm = _make_llm(monkeypatch)
    llm.client = _FakeClient([[_Chunk(FINISH_TEXT)]])
    agent = ReActAgent(llm, max_steps=5)
    # 换一个小容量的短期记忆，逼出截断
    agent._context = Memory({"role": "system", "content": "系统提示"}, 120)

    questions = 10
    for i in range(questions):
        await agent.run(f"问题{i}")

    kept = list(agent._context._context_dict.keys())
    assert len(kept) < questions, f"旧轮次没有被丢掉：{kept}"
    assert kept[0] == 0, "system prompt 必须留着"
    assert kept[-1] == questions, "最新的一轮必须留着"
    assert agent._context._current_capacity <= agent._context._threshold
