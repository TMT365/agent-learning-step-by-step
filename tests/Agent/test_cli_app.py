"""
CLI 层测试：交互循环与依赖注入。

重点验证三件事：
    1. 交互循环只维护一份（src/cli/app.py），两种 Agent 模式共用；
    2. 依赖注入方向正确 —— agent 只通过 event_sink 发事件，不认识 rich；
    3. 循环的边界行为：退出、清空、异常兜底。
"""
from __future__ import annotations

import io

import pytest
from rich.console import Console

from src.cli.app import ChatApp
from src.core.events import AgentEvent, EventType
from src.ui.renderer import RecordingRenderer


class FakeAgent:
    """一个假的 Agent，记录收到的问题。"""

    def __init__(self, answers: list[str] | None = None, raise_on_run: Exception | None = None) -> None:
        self.questions: list[str] = []
        self.cleared = 0
        self.answers = answers or []
        self.raise_on_run = raise_on_run

    async def run(self, question: str) -> str:
        self.questions.append(question)
        if self.raise_on_run is not None:
            raise self.raise_on_run
        return self.answers.pop(0) if self.answers else "ok"

    def clear(self) -> None:
        self.cleared += 1


@pytest.fixture()
def console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False, color_system=None, width=80)


@pytest.fixture()
def fake_prompt(monkeypatch):
    """把 prompt_toolkit.prompt 换成按脚本返回的假输入。"""
    import src.cli.app as app_module

    def _install(inputs: list[str]):
        queue = list(inputs)

        async def fake_prompt(text: str = "") -> str:
            if not queue:
                raise EOFError
            return queue.pop(0)

        monkeypatch.setattr(app_module, "prompt", fake_prompt)

    return _install


class TestChatAppLoop:
    async def test_正常提问会被传给agent(self, console, fake_prompt):
        fake_prompt(["你好", "q"])
        agent = FakeAgent()
        await ChatApp(agent, RecordingRenderer(), console).run()

        assert agent.questions == ["你好"]

    async def test_退出指令不触发agent(self, console, fake_prompt):
        fake_prompt(["q"])
        agent = FakeAgent()
        await ChatApp(agent, RecordingRenderer(), console).run()

        assert agent.questions == []
        assert "GoodBye" in console.file.getvalue()

    async def test_多种退出写法都生效(self, console, fake_prompt):
        for command in ("q", "quit", "exit", "EXIT", "Quit"):
            fake_prompt([command])
            agent = FakeAgent()
            await ChatApp(agent, RecordingRenderer(), console).run()
            assert agent.questions == [], f"{command} 应该能退出"

    async def test_clear指令清空上下文且不提问(self, console, fake_prompt):
        fake_prompt(["clear", "q"])
        agent = FakeAgent()
        await ChatApp(agent, RecordingRenderer(), console).run()

        assert agent.cleared == 1
        assert agent.questions == []

    async def test_空输入被忽略(self, console, fake_prompt):
        fake_prompt(["   ", "q"])
        agent = FakeAgent()
        await ChatApp(agent, RecordingRenderer(), console).run()

        assert agent.questions == []

    async def test_输入会被strip(self, console, fake_prompt):
        fake_prompt(["  前后有空格  ", "q"])
        agent = FakeAgent()
        await ChatApp(agent, RecordingRenderer(), console).run()

        assert agent.questions == ["前后有空格"]

    async def test_异常不会终止会话(self, console, fake_prompt):
        """一轮出错后还能继续提问 —— 交互循环必须扛住单轮失败。"""
        fake_prompt(["坏问题", "好问题", "q"])
        agent = FakeAgent(raise_on_run=RuntimeError("炸了"))
        await ChatApp(agent, RecordingRenderer(), console).run()

        assert agent.questions == ["坏问题", "好问题"]
        assert "炸了" in console.file.getvalue()

    async def test_eof时干净退出(self, console, fake_prompt):
        fake_prompt([])  # 直接 EOF
        agent = FakeAgent()
        await ChatApp(agent, RecordingRenderer(), console).run()

        assert agent.questions == []

    async def test_renderer的start和stop都被调用(self, console, fake_prompt):
        fake_prompt(["q"])
        renderer = RecordingRenderer()
        await ChatApp(FakeAgent(), renderer, console).run()

        assert renderer.started is True
        assert renderer.stopped is True


class TestDependencyInjection:
    async def test_agent事件通过sink到达renderer(self, console, fake_prompt):
        """这是整个架构的关键接缝：agent 发事件 → renderer 收到。"""

        class EventingAgent(FakeAgent):
            def __init__(self, sink):
                super().__init__()
                self._sink = sink

            async def run(self, question: str) -> str:
                self._sink(AgentEvent(type=EventType.ANSWER, text="来自 agent 的答案"))
                return "ok"

        renderer = RecordingRenderer()
        fake_prompt(["提问", "q"])
        await ChatApp(EventingAgent(renderer.emit), renderer, console).run()

        assert renderer.text_of_type(EventType.ANSWER) == "来自 agent 的答案"

    def test_ui层不导入业务层(self):
        """依赖方向检查：src/ui 绝不能 import src/agent / src/llm。"""
        import src.ui.widgets
        import src.ui.chat
        import src.ui.rich_renderer
        import src.ui.renderer

        for module in (src.ui.widgets, src.ui.chat, src.ui.rich_renderer, src.ui.renderer):
            with open(module.__file__, encoding="utf-8") as fh:
                text = fh.read()
            for forbidden in ("from src.agent", "import src.agent",
                              "from src.llm", "import src.llm",
                              "from src.tools", "import src.tools"):
                assert forbidden not in text, f"{module.__name__} 不应导入 {forbidden}"

    def test_agent层不导入ui库(self):
        """依赖方向检查：src/agent 不能认识 rich / textual / src.ui。"""
        import src.agent.base
        import src.agent.react
        import src.agent.fun_call

        for module in (src.agent.base, src.agent.react, src.agent.fun_call):
            with open(module.__file__, encoding="utf-8") as fh:
                text = fh.read()
            for forbidden in ("import rich", "from rich",
                              "import textual", "from textual",
                              "from src.ui", "import src.ui"):
                assert forbidden not in text, f"{module.__name__} 不应导入 {forbidden}"

    def test_llm层不导入ui库(self):
        import src.llm.llm as llm_module

        with open(llm_module.__file__, encoding="utf-8") as fh:
            text = fh.read()
        for forbidden in ("import rich", "from rich", "from src.ui", "import src.ui"):
            assert forbidden not in text, f"llm 不应导入 {forbidden}"


class TestAgentEventEmission:
    """验证 agent 真的在发事件（用假的 LLM 驱动 ReActAgent）。"""

    async def test_react_发出用户输入与答案事件(self, monkeypatch):
        from src.agent.react import ReActAgent

        class FakeLLM:
            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                yield "Thought: 我想想\n"
                yield "Action: Finish[最终答案是42]\n"

        recorder = RecordingRenderer()
        agent = ReActAgent(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        answer = await agent.run("问个问题")

        assert answer == "最终答案是42"
        assert "user_input" in recorder.types()
        assert "answer" in recorder.types()

    async def test_react_思考过程是流式事件(self, monkeypatch):
        from src.agent.react import ReActAgent

        class FakeLLM:
            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                yield "Thought: 第一片\n"
                yield "Thought: 第二片\n"
                yield "Action: Finish[好]\n"

        recorder = RecordingRenderer()
        agent = ReActAgent(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        await agent.run("问题")

        thoughts = recorder.of_type(EventType.THOUGHT)
        # 两片增量 + 本轮结束时的一次固化（final=True）
        assert len(thoughts) == 3
        # 同一段思考的所有事件都共享 stream_id
        assert thoughts[0].stream_id == thoughts[1].stream_id == thoughts[2].stream_id
        assert thoughts[0].stream_id is not None
        # 前两片是增量（final=False），最后一片是本轮的完整内容（final=True）
        assert [t.final for t in thoughts] == [False, False, True]
        # 固化事件携带的是整段思考，而不是最后一片
        assert thoughts[-1].text == " 第一片\n 第二片\n"

    async def test_fun_call_发出用户输入与答案事件(self):
        from src.agent.fun_call import FunctionCall

        class FakeLLM:
            tools_call: list = []

            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                yield "这是一段回答"

        recorder = RecordingRenderer()
        agent = FunctionCall(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        answer = await agent.run("问个问题")

        assert answer == "这是一段回答"
        assert "user_input" in recorder.types()
        assert "answer" in recorder.types()

    async def test_fun_call_答案流被终结(self):
        """回归：答案流必须以 final=True 收尾，否则 UI 上内容会重复。"""
        from src.agent.fun_call import FunctionCall

        class FakeLLM:
            tools_call: list = []

            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                yield "第一片"
                yield "第二片"

        recorder = RecordingRenderer()
        agent = FunctionCall(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        await agent.run("问个问题")

        answers = recorder.of_type(EventType.ANSWER)
        assert answers
        final = [e for e in answers if e.final]
        assert len(final) == 1, f"应该只有一个终结答案，实际 {len(final)}"
        # 终结事件的 stream_id 必须和流式分片一致
        assert final[0].stream_id == answers[0].stream_id
        assert final[0].text == "第一片第二片"

    async def test_没有sink时agent不报错(self):
        """向后兼容：不注入 sink 时行为与改造前一致（不崩即可）。"""
        from src.agent.react import ReActAgent

        class FakeLLM:
            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                yield "Action: Finish[好]\n"

        agent = ReActAgent(FakeLLM(), max_steps=2)
        assert await agent.run("问题") == "好"

    async def test_react_答案流只固化一次(self):
        """回归：答案流被固化两次的话，UI 上会出现两个 Agent 面板。

        背景：_run_llm_turn 在本轮结束时已经固化过 answer 段落了；
        run() 里的 _notify_final_answer 再固化一次就会重复。
        """
        from src.agent.react import ReActAgent

        class FakeLLM:
            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                yield "Action: Finish[好]\n"

        recorder = RecordingRenderer()
        agent = ReActAgent(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        assert await agent.run("问题") == "好"

        finals = [
            e for e in recorder.of_type(EventType.ANSWER) if e.final
        ]
        assert len(finals) == 1, f"答案流只能固化一次，实际 {len(finals)} 次"
        assert finals[0].text == "好"

    async def test_react_思考流只固化一次(self):
        """回归：思考段落本轮结束时固化一次即可，逐片固化会把一句话拆成多行。"""
        from src.agent.react import ReActAgent

        class FakeLLM:
            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                yield "Thought: 第一片\n"
                yield "Thought: 第二片\n"
                yield "Action: Finish[好]\n"

        recorder = RecordingRenderer()
        agent = ReActAgent(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        await agent.run("问题")

        finals = [
            e for e in recorder.of_type(EventType.THOUGHT) if e.final
        ]
        assert len(finals) == 1, f"思考流只能固化一次，实际 {len(finals)} 次"
        assert finals[0].text == " 第一片\n 第二片\n"


class TestEndToEndRendering:
    """端到端：完整跑一轮 ReAct，看最终输出里有没有重复内容。"""

    async def test_完整回合输出没有重复(self, console):
        """回归：以前这里会出现两个 Agent 面板、两张工具卡。

        这类问题单元测试看不出来 —— 单个事件的行为都对，
        但串起来就会重复。必须以「整轮会话」为单位断言。
        """
        from src.agent.react import ReActAgent

        class FakeLLM:
            def __init__(self):
                self.calls = 0

            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                self.calls += 1
                if self.calls == 1:
                    yield "Thought: 先想想办法\n"
                    yield "Action: Finish[最终结论]\n"
                else:
                    yield "Thought: 补充一下\n"
                    yield "Action: Finish[最终结论]\n"

        recorder = RecordingRenderer()
        agent = ReActAgent(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        await agent.run("问题")

        answers = recorder.of_type(EventType.ANSWER)
        # 流式分片 + 终结事件，同一个 stream_id，只应固化成一块
        final_answers = [e for e in answers if e.final]
        assert len(final_answers) == 1, f"应该只有一个最终答案事件，实际 {len(final_answers)}"
        assert final_answers[0].text == "最终结论"

        # 终结事件的 stream_id 必须和流式分片一致，UI 才能合并
        streamed = [e for e in answers if not e.final]
        if streamed:
            assert streamed[-1].stream_id == final_answers[0].stream_id

    async def test_思考与动作在结束时固化(self, console):
        """thought / action 是自洽的一段，结束时必须发 final=True。

        否则它们会一直挂在「活动块」里，直到会话结束才被刷出来 ——
        屏幕上看起来就是「先出现答案、再出现思考」。

        注意 ReAct 协议里 ``Finish[...]`` 会被解析器判成 answer 事件，
        只有真正的工具调用（``tool_name[...]``）才是 action 事件。
        """
        from src.agent.react import ReActAgent

        class FakeLLM:
            def __init__(self):
                self.calls = 0

            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                self.calls += 1
                if self.calls == 1:
                    yield "Thought: 我在想\n"
                    yield "Action: get_weather[北京]\n"
                else:
                    yield "Thought: 想完了\n"
                    yield "Action: Finish[好]\n"

        recorder = RecordingRenderer()
        agent = ReActAgent(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        await agent.run("问题")

        thoughts = recorder.of_type(EventType.THOUGHT)
        assert thoughts, "应该有思考事件"
        assert thoughts[-1].final is True, "思考应该被标记为终结"

        actions = recorder.of_type(EventType.ACTION)
        assert actions, "应该有动作事件"
        assert actions[-1].final is True, "动作应该被标记为终结"

    async def test_工具调用与结果共用一个stream_id(self):
        """工具调用卡要靠 stream_id 把「调用」和「结果」绑在一起。"""
        from src.agent.react import ReActAgent

        class FakeLLM:
            def __init__(self):
                self.calls = 0

            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                self.calls += 1
                if self.calls == 1:
                    yield "Action: get_weather[北京]\n"
                else:
                    yield "Action: Finish[好了]\n"

        recorder = RecordingRenderer()
        agent = ReActAgent(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        await agent.run("北京天气")

        calls = recorder.of_type(EventType.TOOL_CALL)
        results = recorder.of_type(EventType.TOOL_RESULT)
        assert calls and results
        assert calls[0].stream_id == results[0].stream_id, "调用和结果必须共用 stream_id"
        assert results[0].final is True
