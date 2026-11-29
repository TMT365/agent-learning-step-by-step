"""
Rich 展示层测试。

用 ``io.StringIO`` 当 Console 的输出目标，这样能直接断言终端里到底写了什么，
而且不需要真终端（CI 里也能跑）。
"""
from __future__ import annotations

import io

import pytest
from rich.console import Console

from src.core.events import (
    META_ARGUMENTS,
    META_DURATION_MS,
    META_ERROR_KIND,
    META_OK,
    META_TOOL_NAME,
    AgentEvent,
    EventType,
)
from src.ui.chat import ChatView
from src.ui.console import get_console, is_interactive
from src.ui.renderer import NullRenderer, RecordingRenderer, Renderer
from src.ui.rich_renderer import RichRenderer


@pytest.fixture()
def console() -> Console:
    """一个写入内存缓冲区的 Console（不产生 ANSI 颜色码）。"""
    return Console(file=io.StringIO(), force_terminal=False, color_system=None, width=80)


def buffer_text(console: Console) -> str:
    """取出 Console 缓冲区里的纯文本。"""
    return console.file.getvalue()


class TestRendererInterface:
    def test_录制器收集事件(self):
        recorder = RecordingRenderer()
        recorder.emit(AgentEvent(type=EventType.ANSWER, text="你好"))
        recorder.emit(AgentEvent(type=EventType.NOTICE, text="提示"))

        assert recorder.types() == ["answer", "notice"]
        assert recorder.text_of_type(EventType.ANSWER) == "你好"

    def test_空渲染器不产生输出(self, console: Console):
        null = NullRenderer()
        null.start()
        null.emit(AgentEvent(type=EventType.ANSWER, text="x"))
        null.render([AgentEvent(type=EventType.ANSWER, text="y")])
        null.stop()

        assert buffer_text(console) == ""

    def test_renderer_是抽象基类(self):
        with pytest.raises(TypeError):
            Renderer()  # type: ignore[abstract]

    def test_默认实现不支持live且忽略忙碌状态(self):
        recorder = RecordingRenderer()
        assert recorder.supports_live() is False
        recorder.set_busy(True)
        assert recorder.busy_states == [True]


class TestRichRendererOutput:
    def test_用户输入与答案都会渲染(self, console: Console):
        renderer = RichRenderer(console)
        renderer.start()
        renderer.emit(AgentEvent(type=EventType.USER_INPUT, text="今天天气如何"))
        renderer.emit(AgentEvent(type=EventType.ANSWER, text="晴，25度"))
        renderer.stop()

        text = buffer_text(console)
        assert "今天天气如何" in text
        assert "晴，25度" in text

    def test_工具调用卡包含工具名与参数(self, console: Console):
        renderer = RichRenderer(console)
        renderer.start()
        renderer.emit(AgentEvent(
            type=EventType.TOOL_CALL, text="",
            meta={META_TOOL_NAME: "get_weather", META_ARGUMENTS: '{"city": "北京"}'},
        ))
        renderer.stop()

        text = buffer_text(console)
        assert "get_weather" in text
        assert "北京" in text

    def test_工具结果显示成功与耗时(self, console: Console):
        renderer = RichRenderer(console)
        renderer.start()
        renderer.emit(AgentEvent(
            type=EventType.TOOL_RESULT, text='{"temp": 25}',
            meta={META_TOOL_NAME: "get_weather", META_OK: True, META_DURATION_MS: 42.0},
            final=True,
        ))
        renderer.stop()

        text = buffer_text(console)
        assert "成功" in text
        assert "42" in text

    def test_工具失败显示错误类型(self, console: Console):
        renderer = RichRenderer(console)
        renderer.start()
        renderer.emit(AgentEvent(
            type=EventType.TOOL_RESULT, text='{"error": {"type": "tool_not_found"}}',
            meta={META_TOOL_NAME: "nope", META_OK: False,
                  META_DURATION_MS: 1.0, META_ERROR_KIND: "tool_not_found"},
            final=True,
        ))
        renderer.stop()

        text = buffer_text(console)
        assert "失败" in text
        assert "tool_not_found" in text

    def test_错误事件渲染错误面板(self, console: Console):
        renderer = RichRenderer(console)
        renderer.start()
        renderer.emit(AgentEvent(type=EventType.ERROR, text="炸了"))
        renderer.stop()

        assert "炸了" in buffer_text(console)

    def test_流式分片归并为一个块(self, console: Console):
        """同一个 stream_id 的多个分片应该合成一段，不会刷出多行。"""
        renderer = RichRenderer(console)
        renderer.start()
        for piece in ["北", "京", "今", "天", "晴"]:
            renderer.emit(AgentEvent(type=EventType.ANSWER, text=piece, stream_id="answer:1"))
        renderer.stop()

        text = buffer_text(console)
        assert "北京今天晴" in text
        # 不应该出现被切碎的片段各占一行
        assert "北\n" not in text

    def test_不同stream_id分成不同块(self, console: Console):
        renderer = RichRenderer(console)
        renderer.start()
        renderer.emit(AgentEvent(type=EventType.THOUGHT, text="思考A", stream_id="thought:1"))
        renderer.emit(AgentEvent(type=EventType.THOUGHT, text="思考B", stream_id="thought:2"))
        renderer.stop()

        text = buffer_text(console)
        assert "思考A" in text
        assert "思考B" in text

    def test_render_批量渲染(self, console: Console):
        renderer = RichRenderer(console)
        renderer.start()
        renderer.render([
            AgentEvent(type=EventType.USER_INPUT, text="问题"),
            AgentEvent(type=EventType.ANSWER, text="答案"),
        ])
        renderer.stop()

        text = buffer_text(console)
        assert "问题" in text
        assert "答案" in text

    def test_start_stop_幂等(self, console: Console):
        renderer = RichRenderer(console)
        renderer.start()
        renderer.start()
        renderer.stop()
        renderer.stop()
        # 不应该抛异常

    def test_支持live(self, console: Console):
        assert RichRenderer(console).supports_live() is True


class TestChatView:
    def test_未终结的流式块在stop时固化(self, console: Console):
        """流没结束就 stop，活动块也必须落到输出里，不能丢。"""
        view = ChatView(console)
        view.start()
        view.emit(AgentEvent(type=EventType.ANSWER, text="半句话", stream_id="answer:1"))
        view.stop()

        assert "半句话" in buffer_text(console)

    def test_终结事件立即固化(self, console: Console):
        view = ChatView(console)
        view.start()
        view.emit(AgentEvent(type=EventType.ANSWER, text="完整", stream_id="answer:1", final=True))
        view.stop()

        assert "完整" in buffer_text(console)


class TestNoDuplicateRendering:
    """回归测试：修掉过三个「内容显示两遍」的真实缺陷。

    这三个 bug 都是肉眼看截图才发现的，单元测试没覆盖到，
    所以这里把「不重复」显式钉死，防止再犯。
    """

    def test_终结事件替换而不是追加内容(self, console: Console):
        """final 事件的文本是「这条流的最终内容」，不是「再追加一段」。

        回归背景：流式已经显示了「北京今天晴」，agent 又用同一个
        stream_id 发来 final=True 的完整答案 —— 如果 UI 把它当增量追加，
        屏幕上就会变成「北京今天晴北京今天晴」。
        """
        view = ChatView(console)
        view.start()
        view.emit(AgentEvent(type=EventType.ANSWER, text="北京今天晴", stream_id="answer:1"))
        view.emit(AgentEvent(type=EventType.ANSWER, text="北京今天晴", stream_id="answer:1", final=True))
        view.stop()

        text = buffer_text(console)
        assert text.count("北京今天晴") == 1, f"答案被显示了多遍:\n{text}"

    def test_工具调用与结果合成一张卡(self, console: Console):
        """TOOL_CALL 和 TOOL_RESULT 共用 stream_id → 同一张卡被填满。"""
        view = ChatView(console)
        view.start()
        view.emit(AgentEvent(
            type=EventType.TOOL_CALL, text="", stream_id="tool:get_weather:0",
            meta={META_TOOL_NAME: "get_weather", META_ARGUMENTS: {"city": "北京"}},
        ))
        view.emit(AgentEvent(
            type=EventType.TOOL_RESULT, text='{"temp": 25}', stream_id="tool:get_weather:0",
            final=True, meta={META_TOOL_NAME: "get_weather", META_OK: True, META_DURATION_MS: 12.0},
        ))
        view.stop()

        text = buffer_text(console)
        # 工具名在一张卡里会出现两次（面板标题 + 🔧 标签），
        # 所以不能数名字，要数面板边框的数量。
        assert text.count("╭─") == 1, f"应该只有一张工具卡:\n{text}"
        assert "成功" in text
        assert "北京" in text
        assert "25" in text

    def test_工具卡不会在stop时再刷一遍(self, console: Console):
        """TOOL_RESULT 到达后，对应的活动块必须从活动列表里移除。"""
        view = ChatView(console)
        view.start()
        view.emit(AgentEvent(
            type=EventType.TOOL_CALL, text="", stream_id="tool:x:0",
            meta={META_TOOL_NAME: "x"},
        ))
        view.emit(AgentEvent(
            type=EventType.TOOL_RESULT, text="{}", stream_id="tool:x:0",
            final=True, meta={META_TOOL_NAME: "x", META_OK: True},
        ))
        view.stop()

        text = buffer_text(console)
        assert text.count("🔧") == 1, f"工具调用卡被重复输出:\n{text}"

    def test_用户提问只出现一次(self, console: Console):
        view = ChatView(console)
        view.start()
        view.emit(AgentEvent(type=EventType.USER_INPUT, text="今天天气怎么样"))
        view.stop()

        text = buffer_text(console)
        assert text.count("今天天气怎么样") == 1, f"提问被显示了多遍:\n{text}"


class TestConsoleHelpers:
    def test_get_console_返回单例(self):
        assert get_console() is get_console()

    def test_非交互环境降级(self, monkeypatch):
        """非 TTY 时必须判定为非交互 —— 否则日志里会混进控制字符。"""
        monkeypatch.setattr("sys.stdin", io.StringIO())
        assert is_interactive() is False
