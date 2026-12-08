"""
回归测试：LLM 流式重试时，**失败那一次已经吐出去的内容必须作废**。

⚠️ 为什么重写这个测试：
    上一版（tests/Bugs/test_stream_retry_duplicate_concat.py）是**自证的** ——
    它自己写了一个 FlakyLLM、又自己写了一遍「重试前清空」的循环，
    然后断言自己那几行代码。整个文件没有 import 过 src/llm/llm.py，
    产品代码改坏了它照样绿灯。

    这一版直接驱动**真实的 src/llm/llm.py**（只把传输层 client 换成假的），
    再驱动真实的 FunctionCall agent 和真实的 ChatView。
"""
import httpx
import pytest
from openai import APIConnectionError

from src.agent import FunctionCall
from src.core.events import AgentEvent, EventType
from src.llm import LLM
from src.ui.renderer import RecordingRenderer


# --------------------------------------------------------------------------
# 假传输层：只假装自己是 openai client，行为按剧本走
# --------------------------------------------------------------------------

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
    """假装是 openai client：``chat.completions.create(...)`` 按剧本返回流或抛错。"""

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


def _conn_error() -> APIConnectionError:
    return APIConnectionError(
        request=httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions")
    )


def _stream_then_fail(text: str, exc: BaseException):
    """先吐一段，再在**迭代过程中**抛错 —— 模拟「已经吐了半截才断线」。"""

    def _gen():
        yield _Chunk(text)
        raise exc

    return _gen()


def _make_llm(monkeypatch) -> LLM:
    # 重试之间的退避 sleep(1.5s) 会让测试变慢 —— 直接把它掐掉
    monkeypatch.setattr("src.llm.llm.time.sleep", lambda *_a, **_k: None)
    return LLM(model="test-model", api_key="test-key", base_url="http://127.0.0.1:1/v1")


# --------------------------------------------------------------------------
# LLM 层
# --------------------------------------------------------------------------

def test_think_discards_content_of_the_failed_attempt(monkeypatch):
    """think() 的结果里不能混进失败那次的半截内容。"""
    llm = _make_llm(monkeypatch)
    llm.client = _FakeClient([
        _stream_then_fail("A" * 20, _conn_error()),
        [_Chunk("B" * 20)],
    ])

    text = llm.think([{"role": "user", "content": "你好"}])

    assert "A" not in text, "失败那次的半截内容泄漏到了最终结果里"
    assert text == "B" * 20


def test_think_stream_calls_on_retry_and_content_can_be_discarded(monkeypatch):
    """think_stream 必须在重试前通知调用方，让调用方把上一次的内容作废。"""
    llm = _make_llm(monkeypatch)
    llm.client = _FakeClient([
        _stream_then_fail("A" * 20, _conn_error()),
        [_Chunk("B" * 20)],
    ])

    retries: list[int] = []
    pieces: list[str] = []

    def _on_retry() -> None:
        retries.append(1)
        pieces.clear()  # ← 调用方（agent 层）的责任

    for piece in llm.think_stream([{"role": "user", "content": "你好"}], on_retry=_on_retry):
        pieces.append(piece)

    assert retries == [1], "重试前没有通知调用方"
    assert "".join(pieces) == "B" * 20


# --------------------------------------------------------------------------
# Agent 层（真实 FunctionCall + 真实 LLM）
# --------------------------------------------------------------------------

def test_function_call_agent_answer_has_no_duplicated_content(monkeypatch, tmp_path):
    """agent 收集到的答案不能把两次尝试的内容拼在一起。"""
    monkeypatch.chdir(tmp_path)  # 长期记忆落在 cwd，隔离到临时目录
    llm = _make_llm(monkeypatch)
    llm.client = _FakeClient([
        _stream_then_fail("A" * 20, _conn_error()),
        [_Chunk("B" * 20)],
    ])
    recorder = RecordingRenderer()
    agent = FunctionCall(llm, max_steps=3, event_sink=recorder.emit)

    answer = agent.run("你好")

    assert "A" not in answer
    assert answer == "B" * 20


def test_function_call_agent_emits_stream_reset_on_retry(monkeypatch, tmp_path):
    """重试时必须给 UI 发「本轮重来」信号，否则屏幕上会留着失败那次的半截内容。"""
    monkeypatch.chdir(tmp_path)
    llm = _make_llm(monkeypatch)
    llm.client = _FakeClient([
        _stream_then_fail("A" * 20, _conn_error()),
        [_Chunk("B" * 20)],
    ])
    recorder = RecordingRenderer()
    agent = FunctionCall(llm, max_steps=3, event_sink=recorder.emit)

    agent.run("你好")

    resets = recorder.of_type(EventType.STREAM_RESET)
    assert len(resets) == 1
    assert resets[0].stream_id == "answer:1"


# --------------------------------------------------------------------------
# UI 层（真实 ChatView）
# --------------------------------------------------------------------------

def test_chat_view_drops_the_stale_block_on_stream_reset():
    """收到「本轮重来」后，活动块里的旧内容必须消失，不能和新内容续写在一起。"""
    from rich.console import Console
    from src.ui.chat import ChatView
    import io

    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False, width=80)
    view = ChatView(console=console)
    view.start()

    view.emit(AgentEvent(type=EventType.ANSWER, text="旧内容", stream_id="answer:1"))
    assert view._active["answer:1"].text == "旧内容"

    view.emit(AgentEvent(type=EventType.STREAM_RESET, text="", stream_id="answer:1"))
    assert "answer:1" not in view._active

    view.emit(AgentEvent(type=EventType.ANSWER, text="新内容", stream_id="answer:1"))
    assert view._active["answer:1"].text == "新内容", "旧内容被续写进了新块"

    view.emit(AgentEvent(type=EventType.ANSWER, text="新内容", stream_id="answer:1", final=True))
    view.stop()

    printed = buffer.getvalue()
    assert "新内容" in printed
    assert "旧内容" not in printed
