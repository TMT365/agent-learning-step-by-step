"""针对「输入框」和「Action 参数宽容解析」这两块新增能力的测试。

背景：
    这两个能力是为解决两个线上问题加的：
        1. 输入框 —— Live 动态区把 prompt_toolkit 画的输入行擦掉，
            表现为「敲的字看不见，按回车才一次性出现」。
        2. Action 参数 —— 模型爱写 ``tool[name: Beijing]`` 而不是 JSON，
            以前整串塞进第一个必填参数，工具查不到地点 → 模型反复重试 →
            终端看着像卡死。

本文件只做**新增**测试，不修改任何既有测试文件。
"""
from __future__ import annotations

import io

import pytest
from rich.console import Console

from src.agent.react import ReActAgent
from src.core.events import EventType
from src.ui.renderer import RecordingRenderer


# ----------------------------------------------------------------------
# Action 参数的宽容解析
# ----------------------------------------------------------------------


class TestDecodeToolArgs:
    """_decode_tool_args 的逐级降级：JSON → key:value → 裸字符串。"""

    def test_json对象原样解析(self):
        payload = ReActAgent._decode_tool_args(
            "get_latitude_and_longitude", '{"name": "Beijing"}'
        )
        assert payload == {"name": "Beijing"}

    def test_key_value形式被正确解析(self):
        """回归：模型写 name: Beijing 时，'name: ' 前缀必须被剥掉。"""
        payload = ReActAgent._decode_tool_args(
            "get_latitude_and_longitude", "name: Beijing"
        )
        assert payload == {"name": "Beijing"}

    def test_key_value多参数(self):
        payload = ReActAgent._decode_tool_args(
            "get_latitude_and_longitude", "name: Beijing, count: 3"
        )
        assert payload == {"name": "Beijing", "count": 3}

    def test_key_value里的数组不会被逗号切碎(self):
        """数组值里自带逗号，切分必须括号感知。"""
        payload = ReActAgent._decode_tool_args(
            "get_weather",
            "latitude: [39.9, 31.2], longitude: [116.4, 121.5], "
            "current: [temperature_2m]",
        )
        assert payload["latitude"] == [39.9, 31.2]
        assert payload["longitude"] == [116.4, 121.5]
        assert payload["current"] == ["temperature_2m"]

    def test_key_value标量数组被包成单元素列表(self):
        """模型常写 latitude: 39.9，但 schema 要的是数组。"""
        payload = ReActAgent._decode_tool_args(
            "get_weather",
            "latitude: 39.9, longitude: 116.4, current: [temperature_2m]",
        )
        assert payload["latitude"] == [39.9]
        assert payload["longitude"] == [116.4]

    def test_未知参数名不被当成kv(self):
        """'Beijing: Shanghai' 长得像 kv，但不是合法参数名 → 降级为裸字符串。"""
        payload = ReActAgent._decode_tool_args(
            "get_latitude_and_longitude", "Beijing: Shanghai"
        )
        # 降级到裸字符串 → 整串进第一个必填参数
        assert payload == {"name": "Beijing: Shanghai"}

    def test_裸字符串仍然兼容(self):
        payload = ReActAgent._decode_tool_args(
            "get_latitude_and_longitude", "Beijing"
        )
        assert payload == {"name": "Beijing"}

    def test_类型转换_integer(self):
        payload = ReActAgent._decode_tool_args(
            "get_latitude_and_longitude", "name: Beijing, count: 5"
        )
        assert isinstance(payload["count"], int)
        assert payload["count"] == 5

    def test_类型转换_number(self):
        payload = ReActAgent._decode_tool_args(
            "get_weather", "latitude: [39.9], longitude: [116.4], current: [x]"
        )
        assert isinstance(payload["latitude"][0], float)

    def test_空参数抛错(self):
        with pytest.raises(ValueError):
            ReActAgent._decode_tool_args("get_latitude_and_longitude", "")


class TestSplitKvSegments:
    def test_括号内逗号不切分(self):
        segments = ReActAgent._split_kv_segments("a: [1, 2], b: 3")
        assert segments == ["a: [1, 2]", " b: 3"]

    def test_大括号内逗号不切分(self):
        segments = ReActAgent._split_kv_segments('a: {"x": 1, "y": 2}, b: 3')
        assert len(segments) == 2


# ----------------------------------------------------------------------
# 工具失败必须可见
# ----------------------------------------------------------------------


class TestToolFailureIsVisible:
    """回归：工具失败的原因以前只藏在 observation 的 JSON 里，
    用户在终端上只看到「正在调用模型…」然后就没动静了 —— 看着像卡死。

    现在失败必须额外发一条 ERROR 事件。
    """

    class _FailingLLM:
        def __init__(self):
            self.calls = 0

        def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
            self.calls += 1
            if self.calls == 1:
                # 工具名不存在 → 一定会失败
                yield "Action: no_such_tool_xyz[foo]\n"
            else:
                yield "Action: Finish[放弃]\n"

    async def test_工具失败会发出error事件(self):
        recorder = RecordingRenderer()
        agent = ReActAgent(self._FailingLLM(), max_steps=3, event_sink=recorder.emit)
        await agent.run("问题")

        errors = recorder.of_type(EventType.ERROR)
        assert errors, "工具失败必须发 ERROR 事件，否则用户看不到原因"
        assert "no_such_tool_xyz" in errors[0].text
        assert errors[0].meta.get("tool_name") == "no_such_tool_xyz"

    async def test_工具失败后仍然有工具结果事件(self):
        """失败也要走完 TOOL_CALL → TOOL_RESULT，让 UI 把卡片收尾。"""
        recorder = RecordingRenderer()
        agent = ReActAgent(self._FailingLLM(), max_steps=3, event_sink=recorder.emit)
        await agent.run("问题")

        results = recorder.of_type(EventType.TOOL_RESULT)
        assert results
        assert results[-1].final is True


# ----------------------------------------------------------------------
# 端到端：模型用错的语法 → 工具仍然被正确调用
# ----------------------------------------------------------------------

_registered: dict[str, object] = {}


def _register_fake_tools() -> None:
    """注册两个确定性的假工具（不碰网络），只注册一次。

    用假工具而不是真的 get_latitude_and_longitude，是因为真工具要访问外网，
    测试里那样会变成「网络挂了就红」的不稳定用例。这里要验证的是
    **参数解码 + 类型强制 + 事件流 + 渲染**，与网络无关。
    """
    if _registered:
        return

    from src.tools.argument import Args, Field, ParamType
    from src.tools.tool import tool_manager

    class FakeGeoParams(Args):
        name = Field(ParamType.STR, req=True, desc="The name of the location.")

    @tool_manager.register_tool(FakeGeoParams())
    def fake_geo_lookup(param: dict) -> dict:
        """Look up a place by name (test double)."""
        return {"received": param}

    class FakeWeatherParams(Args):
        latitude = Field(ParamType.ARRAY, req=True, desc="Latitudes.",
                    inner_argument=Field(ParamType.FLOAT, req=True, desc="lat"))
        longitude = Field(ParamType.ARRAY, req=True, desc="Longitudes.",
                    inner_argument=Field(ParamType.FLOAT, req=True, desc="lon"))
        current = Field(ParamType.ARRAY, req=True, desc="Weather variables.",
                    inner_argument=Field(ParamType.STR, req=True, desc="var"))

    @tool_manager.register_tool(FakeWeatherParams())
    def fake_weather_lookup(param: dict) -> dict:
        """Look up weather by coordinates (test double)."""
        return {"received": param}

    _registered.update(
        fake_geo_lookup=fake_geo_lookup, fake_weather_lookup=fake_weather_lookup
    )


class TestEndToEndWrongSyntax:
    """复现线上的真实故障：模型写 ``tool[name: Beijing]`` 而不是 JSON。"""

    async def test_key_value语法仍然把正确参数交给工具(self):
        _register_fake_tools()
        from src.agent.react import ReActAgent

        captured: list[dict] = []

        class FakeLLM:
            def __init__(self):
                self.calls = 0

            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                self.calls += 1
                if self.calls == 1:
                    # 真实模型当时的写法（前缀没有剥掉）
                    yield "Thought: 先查经纬度\n"
                    yield "Action: fake_geo_lookup[name: Beijing]\n"
                else:
                    yield "Action: Finish[查到了]\n"

        recorder = RecordingRenderer()
        agent = ReActAgent(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        answer = await agent.run("北京天气如何")

        assert answer == "查到了"

        results = recorder.of_type(EventType.TOOL_RESULT)
        assert results
        assert results[0].meta.get("ok") is True, (
            f"工具应该成功，实际 meta={results[0].meta}，内容={results[0].text}"
        )
        # 工具真的收到了 {"name": "Beijing"}，而不是 {"name": "name: Beijing"}
        assert '"name": "Beijing"' in results[0].text.replace("'", '"')

    async def test_数组参数按schema强制类型(self):
        _register_fake_tools()
        from src.agent.react import ReActAgent

        class FakeLLM:
            def __init__(self):
                self.calls = 0

            def think_stream(self, chat_history, temperature=0,tools_call_option=False, on_retry=None):
                self.calls += 1
                if self.calls == 1:
                    yield ("Action: fake_weather_lookup[latitude: [39.9], "
                    "longitude: [116.4], current: [temperature_2m]]\n")
                else:
                    yield "Action: Finish[好了]\n"

        recorder = RecordingRenderer()
        agent = ReActAgent(FakeLLM(), max_steps=3, event_sink=recorder.emit)
        await agent.run("天气")

        results = recorder.of_type(EventType.TOOL_RESULT)
        assert results and results[0].meta.get("ok") is True, results and results[0].text
        payload = results[0].text.replace("'", '"')
        assert "39.9" in payload and "116.4" in payload
        assert "temperature_2m" in payload


# ----------------------------------------------------------------------
# 输入框
# ----------------------------------------------------------------------


def _make_console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False, color_system=None, width=80)


class TestInputBox:
    def test_默认提示符只有一个大于号(self):
        """第三轮需求：输入框只保留一个 `>` 提示符，不再有长说明文字。"""
        from src.ui.prompt import CARET, InputBox, PROMPT_TEXT

        assert InputBox().prompt_text == PROMPT_TEXT
        assert PROMPT_TEXT == CARET
        assert PROMPT_TEXT.strip() == ">"
        assert "请输入" not in PROMPT_TEXT

    async def test_非交互模式直接读标准输入(self, monkeypatch):
        """没有 tty 时（管道 / CI）不能去碰 prompt_toolkit。"""
        from src.ui import prompt as prompt_module

        monkeypatch.setattr(prompt_module, "is_interactive", lambda: False)
        monkeypatch.setattr("builtins.input", lambda: "  你好  ")

        box = prompt_module.InputBox(console=_make_console())
        assert await box.ask() == "你好"

    async def test_非交互模式会打印提示符(self, monkeypatch):
        from src.ui import prompt as prompt_module

        console = _make_console()
        monkeypatch.setattr(prompt_module, "is_interactive", lambda: False)
        monkeypatch.setattr("builtins.input", lambda: "x")

        await prompt_module.InputBox(console=console).ask()
        output = console.file.getvalue()
        assert ">" in output
        assert "请输入" not in output

    async def test_交互模式画rich输入框(self, monkeypatch):
        """交互模式：边框和输入行由 prompt_toolkit 同一次渲染产出，文本在框内部。

        注意这里**不能**断言 console 上有边框 —— 新版边框由 prompt_toolkit
        的画布绘制，Rich console 不参与（旧版正是两者各画一半才导致
        文本跑到框外面）。所以改为断言边框容器的结构与标题。
        """
        from src.ui import prompt as prompt_module
        from prompt_toolkit.layout.containers import Window

        console = _make_console()
        monkeypatch.setattr(prompt_module, "is_interactive", lambda: True)

        # 1) 边框容器：圆角 + 标题左对齐（无竖线包裹）
        frame = prompt_module._RichFrame(Window(), title=prompt_module.BOX_TITLE)
        top = frame.container.children[0]
        chars = [getattr(child, "char", None) for child in top.children]
        assert chars[0] == "╭", "左上角应是圆角"
        assert chars[-1] == "╮", "右上角应是圆角"
        assert chars[1] == "─", "标题左侧只有一条横线（Rich 风格）"
        assert len(top.children) == 5, "形状应是 ╭ ─ 标题 ─ ╮，不含包裹竖线"
        bottom = frame.container.children[2]
        assert [getattr(c, "char", None) for c in bottom.children] == ["╰", "─", "╯"]

        # 2) 输入框用的是带标题的会话，且提示符只有一个 `>`
        box = prompt_module.InputBox(console=console)
        session = box._ensure_session()
        assert isinstance(session, prompt_module._TitledSession)
        assert session.frame_title == prompt_module.BOX_TITLE
        assert prompt_module.CARET == "> "

        # 3) 交互模式下 Rich console 不应重复画框（否则又变成框外一行）
        class FakeSession:
            async def prompt_async(self, *_args, **_kwargs):
                return "  hi  "

        monkeypatch.setattr(box, "_ensure_session", lambda: FakeSession())
        assert await box.ask() == "hi"
        assert console.file.getvalue() == "", "边框不该再由 Rich 重复绘制"

    async def test_交互模式输入框只画一次(self, monkeypatch):
        """输入框常驻：连续问几轮，prompt_toolkit 会话只创建一次。"""
        from src.ui import prompt as prompt_module

        console = _make_console()
        monkeypatch.setattr(prompt_module, "is_interactive", lambda: True)

        created = []

        class FakeSession:
            async def prompt_async(self, *_args, **_kwargs):
                return "hi"

        box = prompt_module.InputBox(console=console)

        def fake_ensure():
            if not created:
                created.append(FakeSession())
            return created[0]

        monkeypatch.setattr(box, "_ensure_session", fake_ensure)

        await box.ask()
        await box.ask()
        await box.ask()

        assert len(created) == 1, "会话应当常驻，只创建一次"
        assert console.file.getvalue() == "", "Rich console 不该参与画输入框"

    async def test_交互模式连续多轮复用同一个会话(self, monkeypatch):
        """输入框常驻：连续问几轮都走同一个 prompt_toolkit 会话（历史不丢）。"""
        from src.ui import prompt as prompt_module

        console = _make_console()
        monkeypatch.setattr(prompt_module, "is_interactive", lambda: True)

        class FakeSession:
            def __init__(self):
                self.calls = 0

            async def prompt_async(self, *_args, **_kwargs):
                self.calls += 1
                return f"问题{self.calls}"

        box = prompt_module.InputBox(console=console)
        session = FakeSession()
        monkeypatch.setattr(box, "_ensure_session", lambda: session)

        assert await box.ask() == "问题1"
        assert await box.ask() == "问题2"
        assert await box.ask() == "问题3"
        assert session.calls == 3

    async def test_拿不到会话时退回标准输入(self, monkeypatch):
        from src.ui import prompt as prompt_module

        monkeypatch.setattr(prompt_module, "is_interactive", lambda: True)
        monkeypatch.setattr("builtins.input", lambda: "fallback")

        box = prompt_module.InputBox(console=_make_console())
        monkeypatch.setattr(box, "_ensure_session", lambda: None)

        assert await box.ask() == "fallback"


class TestPauseResumeCoordination:
    """回归：Live 动态区必须让出终端给输入框，否则输入内容看不见。"""

    class _SpyRenderer(RecordingRenderer):
        def __init__(self):
            super().__init__()
            self.pause_calls = 0
            self.resume_calls = 0

        def pause(self):
            self.pause_calls += 1

        def resume(self):
            self.resume_calls += 1

    class _FakeAgent:
        async def run(self, question: str) -> str:
            return question

        def clear(self) -> None:
            pass

    async def test_读输入前pause读完resume(self, monkeypatch):
        import src.cli.app as app_module

        queue = ["你好", "q"]

        async def fake_prompt(text: str = "") -> str:
            if not queue:
                raise EOFError
            return queue.pop(0)

        monkeypatch.setattr(app_module, "prompt", fake_prompt)

        renderer = self._SpyRenderer()
        await app_module.ChatApp(self._FakeAgent(), renderer, _make_console()).run()

        assert renderer.pause_calls >= 1
        assert renderer.resume_calls == renderer.pause_calls

    async def test_输入异常也要resume(self, monkeypatch):
        """输入抛异常时终端必须被放回去，否则动态区永远不再刷新。"""
        import src.cli.app as app_module

        async def boom(text: str = "") -> str:
            raise EOFError

        monkeypatch.setattr(app_module, "prompt", boom)

        renderer = self._SpyRenderer()
        await app_module.ChatApp(self._FakeAgent(), renderer, _make_console()).run()

        assert renderer.pause_calls == renderer.resume_calls == 1

    async def test_模块级prompt默认走输入框(self, monkeypatch):
        """模块级 prompt 是默认输入实现，测试要能替换它。"""
        import src.cli.app as app_module
        import src.ui.prompt as prompt_module

        calls: list[str] = []

        class FakeBox:
            def __init__(self, prompt_text: str = ""):
                calls.append(prompt_text)

            async def ask(self) -> str:
                return "x"

        monkeypatch.setattr(prompt_module, "InputBox", FakeBox)
        assert await app_module.prompt("提示语") == "x"
        assert calls == ["提示语"]
