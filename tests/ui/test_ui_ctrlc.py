"""Ctrl-C（KeyboardInterrupt）处理与「中断后状态干净」的回归测试。

为什么要单独测：
    ``KeyboardInterrupt`` 继承自 ``BaseException``，**不会**被
    ``except Exception`` 捕获 —— 少写一个分支，按下 Ctrl-C 就会
    一屏 traceback，而且整个会话直接结束。这里把三种情况钉死：

    1. 一轮之内被中断 → 只中断这一轮，会话继续；
    2. 中断必须清掉「未终结的流式块」—— 流式 id 每轮复用（answer:1），
        不清就会让下一轮的内容续写到上一轮被中断的半截输出上；
    3. 入口 ``main()`` 兜底，返回退出码而不是抛 traceback。
"""
from __future__ import annotations

import io

import pytest
from rich.console import Console

from src.agent import ReActAgent
from src.cli import app as app_module
from src.cli.app import ChatApp
from src.core.events import AgentEvent, EventType
from src.ui.chat import ChatView


@pytest.fixture()
def console() -> Console:
    """写入内存缓冲区的 Console（不产生 ANSI 颜色码）。"""
    return Console(file=io.StringIO(), force_terminal=False, color_system=None, width=80)


def buffer_text(console: Console) -> str:
    return console.file.getvalue()


class InterruptOnceAgent:
    """第一次 run() 抛 KeyboardInterrupt（模拟用户按 Ctrl-C），之后正常回答。"""

    def __init__(self) -> None:
        self.calls = 0

    async def run(self, question: str) -> str:
        self.calls += 1
        if self.calls == 1:
            raise KeyboardInterrupt
        return f"回答：{question}"

    def clear(self) -> None:
        pass


class SpyRenderer:
    """记录 pause/resume/abort 调用的最小渲染器。"""

    def __init__(self) -> None:
        self.aborted = 0
        self.paused = 0
        self.resumed = 0

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def emit(self, event: AgentEvent) -> None:
        pass

    def render(self, events) -> None:
        pass

    def supports_live(self) -> bool:
        return False

    def set_busy(self, busy: bool) -> None:
        pass

    def pause(self) -> None:
        self.paused += 1

    def resume(self) -> None:
        self.resumed += 1

    def abort(self) -> None:
        self.aborted += 1


@pytest.fixture()
def queue_prompt(monkeypatch):
    """把 src.cli.app.prompt 换成「按队列返回」的假输入。"""

    def install(items):
        text = iter(items)

        async def fake_prompt(*_args, **_kwargs) -> str:
            return next(text)

        monkeypatch.setattr(app_module, "prompt", fake_prompt)

    return install


class TestInTurnInterrupt:
    async def test_一轮内中断打印提示且不打印traceback(self, console, queue_prompt):
        agent = InterruptOnceAgent()
        queue_prompt(["第一问", "q"])
        await ChatApp(agent, SpyRenderer(), console=console).run()

        out = buffer_text(console)
        assert "已中断" in out
        assert "Traceback" not in out
        assert "KeyboardInterrupt" not in out

    async def test_中断后会话继续能处理下一轮(self, console, queue_prompt):
        agent = InterruptOnceAgent()
        queue_prompt(["第一问", "第二问", "q"])
        await ChatApp(agent, SpyRenderer(), console=console).run()

        # 第一轮被中断，第二轮照常执行
        assert agent.calls == 2

    async def test_中断会通知renderer_abort(self, console, queue_prompt):
        renderer = SpyRenderer()
        queue_prompt(["第一问", "q"])
        await ChatApp(InterruptOnceAgent(), renderer, console=console).run()

        assert renderer.aborted == 1
        # 中断之后输入框仍然要走 pause/resume 协调
        assert renderer.paused == renderer.resumed

    async def test_没有renderer时中断也不炸(self, console, queue_prompt):
        queue_prompt(["第一问", "q"])
        await ChatApp(InterruptOnceAgent(), None, console=console).run()
        assert "已中断" in buffer_text(console)


class TestAbortDiscardsStream:
    def test_abort清空活动块(self, console):
        view = ChatView(console)
        view.start()
        view.emit(AgentEvent(type=EventType.ANSWER, text="半截", stream_id="answer:1"))
        assert view._active, "前置条件：应当有一个未终结的活动块"

        view.abort()
        assert view._active == {}

    def test_中断后同stream_id不会续写旧块(self, console):
        """回归：流式 id 每轮复用，被中断的半截不能粘到下一轮上。"""
        view = ChatView(console)
        view.start()
        view.emit(AgentEvent(type=EventType.ANSWER, text="半截", stream_id="answer:1"))
        view.abort()

        view.emit(AgentEvent(type=EventType.ANSWER, text="新的", stream_id="answer:1", final=True))
        view.stop()

        out = buffer_text(console)
        assert "新的" in out
        assert "半截新的" not in out
        assert "半截" not in out

    def test_abort是空操作也能安全调用(self, console):
        view = ChatView(console)
        view.abort()          # 没有 start、没有活动块
        view.abort()          # 幂等
        assert view._active == {}


class TestEntryPointExitCode:
    @staticmethod
    async def _raise_keyboard_interrupt(self):
        raise KeyboardInterrupt

    @staticmethod
    async def _raise_eof(self):
        raise EOFError

    @staticmethod
    async def _ok(self):
        return None

    async def test_main在Ctrl_C时返回130(self, monkeypatch):
        from src.cli import react_app

        monkeypatch.setattr(react_app, "build_renderer", lambda: SpyRenderer())
        monkeypatch.setattr(react_app, "build_agent", lambda renderer: InterruptOnceAgent())
        monkeypatch.setattr(ChatApp, "run", TestEntryPointExitCode._raise_keyboard_interrupt)

        assert await react_app.main() == 130

    async def test_main在EOF时返回0(self, monkeypatch):
        from src.cli import react_app

        monkeypatch.setattr(react_app, "build_renderer", lambda: SpyRenderer())
        monkeypatch.setattr(react_app, "build_agent", lambda renderer: InterruptOnceAgent())
        monkeypatch.setattr(ChatApp, "run", TestEntryPointExitCode._raise_eof)

        assert await react_app.main() == 0

    async def test_main正常结束返回0(self, monkeypatch):
        from src.cli import fun_call_app

        monkeypatch.setattr(fun_call_app, "build_renderer", lambda: SpyRenderer())
        monkeypatch.setattr(fun_call_app, "build_agent", lambda renderer: InterruptOnceAgent())
        monkeypatch.setattr(ChatApp, "run", TestEntryPointExitCode._ok)

        assert await fun_call_app.main() == 0


class ScriptedLLM:
    """按脚本逐次吐出 chunk 的假 LLM。"""

    def __init__(self, scripts) -> None:
        self.scripts = list(scripts)
        self.calls = 0
        self.thinking_content = ""
        self.final_content = ""

    def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
        index = min(self.calls, len(self.scripts) - 1)
        self.calls += 1
        yield from self.scripts[index]


class TestFinalizedStreamsPerTurn:
    async def test_第二轮走纯文本兜底时答案也能发出事件(self, tmp_path, monkeypatch):
        """回归：``_finalized_streams`` 不清空会吞掉后续轮次的最终答案。

        流式 id 里带 step（``answer:1``），而 step 每轮从 1 重新数。

        必须构造这个组合才能咬住 bug：
            · 第 1 轮 ``Action: Finish[...]`` → 解析器吐出 answer 分片 →
            ``answer:1`` 被记进 ``_finalized_streams``；
            · 第 2 轮模型直接说人话（没有 Thought/Action/Finish）→ 走
            ``_extract_plain_answer`` 兜底分支，而这条分支**唯一的输出通道**
            是 ``_notify_final_answer(..., step=1)`` —— 它又会用同一个
            ``answer:1``。若集合没清空，这次调用会被判成「已固化」直接 return，
            用户第 2 轮就看不到任何答案。
        """
        monkeypatch.chdir(tmp_path)   # 长期记忆按 cwd 落盘，隔离到临时目录
        llm = ScriptedLLM([
            ["Thought: 直接答\n", "Action: Finish[第一轮答案]\n"],
            ["最终答案是 42\n"],           # 没有 Finish、没有 Action
        ])
        answers: list[str] = []

        def sink(event: AgentEvent) -> None:
            if event.type is EventType.ANSWER and event.final:
                answers.append(event.text)

        agent = ReActAgent(llm, max_steps=3, event_sink=sink)

        assert await agent.run("问一") == "第一轮答案"
        assert await agent.run("问二") == "最终答案是 42"
        assert "第一轮答案" in answers
        assert "最终答案是 42" in answers, f"第二轮的答案没有发事件，实际收到：{answers}"
