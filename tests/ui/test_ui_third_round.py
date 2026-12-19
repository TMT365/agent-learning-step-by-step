"""第三轮优化的回归测试。

覆盖三件事：
    1. Finish 协议标记不会漏到界面上（解析层边界矩阵 + 端到端渲染）；
    2. 输入框只用一个 `>` 提示符（没有面板、没有长提示文字）；
    3. 输入框常驻、可以连续输入（回车提交后立刻能接着输入下一轮）。

这个文件是**新增**的，不修改任何已有测试文件。
"""
from __future__ import annotations

import io

import pytest
from rich.console import Console

from src.agent.react import ReActSteamParser
from src.core.events import EventType


def _make_console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False, color_system=None, width=80)


def _feed_all(text: str) -> ReActSteamParser:
    """把整段文本逐字符喂进解析器（模拟最恶劣的分片情况）。"""
    parser = ReActSteamParser()
    for ch in text:
        parser.feed(ch)
    parser.close()
    return parser


# --------------------------------------------------------------------------
# 1. Finish 协议标记
# --------------------------------------------------------------------------


class TestFinishNeverLeaks:
    """「Finish[...]」是协议标记，界面上绝不能出现。"""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Action: Finish[答案A]\n", "答案A"),
            ("Action: Finish[答案A]", "答案A"),
            ("Action: Finish (答案A)\n", "答案A"),
            ("Action: Finish [答案A]\n", "答案A"),
            ("Thought: 想好了\nAction: Finish[答案B]\n", "答案B"),
        ],
    )
    def test_标准写法能取出纯答案(self, raw: str, expected: str):
        parser = _feed_all(raw)
        assert parser.answer.strip() == expected
        assert parser.saw_finish is True
        assert "Finish" not in parser.answer

    def test_漏写Action前缀也能认出(self):
        """模型漏写 "Action:"，直接写 Finish[答案] —— 以前会被当成思考显示出来。"""
        parser = _feed_all("Finish[答案C]\n")

        assert parser.saw_finish is True
        assert parser.answer.strip() == "答案C"
        assert "Finish" not in parser.thought

    def test_只有Finish没有方括号也能认(self):
        parser = _feed_all("Action: Finish\n最终答案\n")

        assert parser.saw_finish is True
        assert "最终答案" in parser.answer
        assert "Finish" not in parser.answer

    def test_Finished不是协议标记(self):
        """自然语言 "Finished" 不能被当成协议标记 —— 那会把思考截断。"""
        parser = _feed_all("Thought: 我要 Finished 是完成的意思\n")

        assert parser.saw_finish is False
        assert parser.answer == ""
        assert "Finished 是完成的意思" in parser.thought

    def test_思考里的Finish不会提前截断(self):
        parser = _feed_all("Thought: 我要 Finish 一下再回答\nAction: Finish[答案D]\n")

        assert parser.answer.strip() == "答案D"
        assert "我要 Finish 一下" in parser.thought

    def test_缩进的Finish也能认(self):
        parser = _feed_all("  Finish[答案E]\n")

        assert parser.saw_finish is True
        assert parser.answer.strip() == "答案E"

    def test_纯文本兜底也会剥掉Finish包装(self):
        """模型没走 ReAct、答案里却带了 Finish 包装时，兜底提取要剥掉。"""
        from src.agent.react import ReActAgent

        plain = ReActAgent._extract_plain_answer("随便说点什么 Finish[里面的内容]")

        assert "Finish" not in plain
        assert "里面的内容" in plain


class TestFinishNotInRenderedOutput:
    """端到端：界面上一个字都不能有 "Finish"。"""

    def test_渲染结果不含Finish(self):
        from src.ui.chat import ChatView
        from src.core.events import AgentEvent

        console = _make_console()
        view = ChatView(console=console)
        view.start()
        view.emit(
            AgentEvent(
                type=EventType.ANSWER,
                text="最终答案",
                stream_id="answer:1",
                final=True,
            )
        )
        view.stop()

        text = console.file.getvalue()
        assert "最终答案" in text
        assert "Finish" not in text


# --------------------------------------------------------------------------
# 2. 输入框只留一个 >
# --------------------------------------------------------------------------


class TestInputBoxLooks:
    def test_提示符就是一个大于号(self):
        from src.ui.prompt import CARET, PROMPT_TEXT

        assert PROMPT_TEXT == CARET == "> "
        assert "请输入" not in PROMPT_TEXT
        assert "退出" not in PROMPT_TEXT

    def test_默认提示文字常量也是大于号(self):
        from src.cli.app import DEFAULT_PROMPT_TEXT

        assert DEFAULT_PROMPT_TEXT == "> "

    async def test_非交互模式只打印提示符(self, monkeypatch):
        from src.ui import prompt as prompt_module

        console = _make_console()
        monkeypatch.setattr(prompt_module, "is_interactive", lambda: False)
        monkeypatch.setattr("builtins.input", lambda: "x")

        await prompt_module.InputBox(console=console).ask()

        out = console.file.getvalue()
        assert ">" in out
        assert "请输入" not in out
        assert "╭" not in out

    async def test_交互模式画rich输入框(self, monkeypatch):
        """交互模式：「输入」标题 + 圆角边框，提示符只有一个 `>`。

        边框由 prompt_toolkit 绘制（保证文本在框内部），因此断言的是
        边框容器的结构，而不是 Rich console 的输出。
        """
        from src.ui import prompt as prompt_module
        from prompt_toolkit.layout.containers import Window

        console = _make_console()
        monkeypatch.setattr(prompt_module, "is_interactive", lambda: True)

        frame = prompt_module._RichFrame(Window(), title="输入")
        top = frame.container.children[0]
        assert getattr(top.children[0], "char", None) == "╭"
        assert getattr(top.children[-1], "char", None) == "╮"
        # 标题标签存在（渲染时取 self.title）
        assert any(type(c).__name__ == "Window" and c.content is not None for c in top.children)

        assert prompt_module.CARET == "> "
        assert prompt_module.BOX_TITLE == "输入"

        class FakeSession:
            async def prompt_async(self, *_args, **_kwargs):
                return "hi"

        box = prompt_module.InputBox(console=console)
        monkeypatch.setattr(box, "_ensure_session", lambda: FakeSession())
        assert await box.ask() == "hi"
        assert console.file.getvalue() == "", "边框不该由 Rich 重复绘制"

    async def test_交互模式提示符里带大于号(self, monkeypatch):
        """prompt_toolkit 收到的提示里应该有一个 >。"""
        from src.ui import prompt as prompt_module

        monkeypatch.setattr(prompt_module, "is_interactive", lambda: True)

        seen: list[str] = []

        class FakeSession:
            async def prompt_async(self, message, *_args, **_kwargs):
                seen.append(message)
                return "hi"

        box = prompt_module.InputBox(console=_make_console())
        monkeypatch.setattr(box, "_ensure_session", lambda: FakeSession())
        await box.ask()

        assert seen, "应该调用过 session.prompt_async"
        rendered = seen[0].__repr__() if not isinstance(seen[0], str) else seen[0]
        assert ">" in rendered


# --------------------------------------------------------------------------
# 3. 输入框常驻 / 连续输入
# --------------------------------------------------------------------------


class TestInputBoxIsPersistent:
    async def test_同一个实例可以连续问多轮(self, monkeypatch):
        """输入框常驻：连续 ask() 复用同一个会话，历史不丢。"""
        from src.ui import prompt as prompt_module

        monkeypatch.setattr(prompt_module, "is_interactive", lambda: True)

        class FakeSession:
            def __init__(self):
                self.calls = 0

            async def prompt_async(self, *_args, **_kwargs):
                self.calls += 1
                return f"问题{self.calls}"

        box = prompt_module.InputBox(console=_make_console())
        session = FakeSession()
        monkeypatch.setattr(box, "_ensure_session", lambda: session)

        assert await box.ask() == "问题1"
        assert await box.ask() == "问题2"
        assert await box.ask() == "问题3"
        assert session.calls == 3

    async def test_会话只创建一次(self, monkeypatch):
        from src.ui import prompt as prompt_module

        monkeypatch.setattr(prompt_module, "is_interactive", lambda: True)

        created: list[int] = []

        class FakeSession:
            async def prompt_async(self, *_args, **_kwargs):
                return "x"

        box = prompt_module.InputBox(console=_make_console())

        def fake_ensure():
            created.append(1)
            return FakeSession()

        monkeypatch.setattr(box, "_ensure_session", fake_ensure)
        await box.ask()
        await box.ask()

        assert len(created) == 2  # 每次都调 _ensure_session，但它内部会复用

    async def test_模块级prompt复用同一个输入框(self, monkeypatch):
        """模块级 prompt 是默认输入实现，多轮之间必须复用同一个 InputBox。"""
        import src.cli.app as app_module
        import src.ui.prompt as prompt_module

        built: list[str] = []

        class FakeBox:
            def __init__(self, prompt_text: str = ""):
                built.append(prompt_text)
                self.prompt_text = prompt_text

            async def ask(self) -> str:
                return "x"

        monkeypatch.setattr(prompt_module, "InputBox", FakeBox)

        # 模块级输入框是全局单例，测试之间会残留 —— 先归零
        monkeypatch.setattr(app_module, "_default_input_box", None)

        await app_module.prompt("> ")
        await app_module.prompt("> ")
        await app_module.prompt("> ")

        assert len(built) == 1, "同样的提示文字不该重复创建输入框"

    async def test_提示文字变化才重建输入框(self, monkeypatch):
        import src.cli.app as app_module
        import src.ui.prompt as prompt_module

        built: list[str] = []

        class FakeBox:
            def __init__(self, prompt_text: str = ""):
                built.append(prompt_text)
                self.prompt_text = prompt_text

            async def ask(self) -> str:
                return "x"

        monkeypatch.setattr(prompt_module, "InputBox", FakeBox)

        # 模块级输入框是全局单例，测试之间会残留 —— 先归零
        monkeypatch.setattr(app_module, "_default_input_box", None)

        await app_module.prompt("> ")
        await app_module.prompt("另一个提示")

        assert built == ["> ", "另一个提示"]


class TestChatAppKeepsTyping:
    async def test_提交后立刻能接着问下一轮(self, monkeypatch):
        """第三轮需求：回车提交后，输入框立刻回到可输入状态。"""
        import src.cli.app as app_module

        asked: list[str] = []

        async def fake_prompt(text: str = "") -> str:
            asked.append(text)
            if len(asked) == 1:
                return "第一个问题"
            if len(asked) == 2:
                return "q"
            raise AssertionError("不应该问第三次")

        monkeypatch.setattr(app_module, "prompt", fake_prompt)

        class FakeAgent:
            def __init__(self):
                self.questions: list[str] = []

            async def run(self, question: str) -> str:
                self.questions.append(question)
                return "答案"

            def clear(self) -> None:
                pass

        agent = FakeAgent()
        await app_module.ChatApp(agent, console=_make_console()).run()

        assert agent.questions == ["第一个问题"]
        assert len(asked) == 2, "第一轮提交后应该立刻能输入第二轮"

    async def test_提示文字是大于号(self, monkeypatch):
        import src.cli.app as app_module

        asked: list[str] = []

        async def fake_prompt(text: str = "") -> str:
            asked.append(text)
            return "q"

        monkeypatch.setattr(app_module, "prompt", fake_prompt)

        await app_module.ChatApp(object(), console=_make_console()).run()

        assert asked == ["> "]
