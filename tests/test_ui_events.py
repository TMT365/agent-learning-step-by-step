"""
契约层测试：src/core/events.py

这一层的保证是「结构稳定」——
如果有人改了字段名或事件类型名，上层（agent / ui）会跟着坏掉，
所以这里要把形状钉死。
"""
from __future__ import annotations

import json

import pytest

from src.core.events import (
    META_ARGUMENTS,
    META_DURATION_MS,
    META_ERROR_KIND,
    META_MODEL,
    META_OK,
    META_STEP,
    META_TITLE,
    META_TOOL_NAME,
    AgentEvent,
    EventType,
)


class TestEventType:
    def test_所有事件类型都是字符串枚举(self):
        """继承 str 是刻意的：事件要能直接 json.dumps。"""
        assert EventType.THOUGHT == "thought"
        assert EventType.ANSWER == "answer"
        assert EventType.TOOL_CALL == "tool_call"
        assert EventType.TOOL_RESULT == "tool_result"
        assert EventType.USER_INPUT == "user_input"
        assert EventType.ACTION == "action"
        assert EventType.ERROR == "error"
        assert EventType.NOTICE == "notice"
        assert EventType.STATUS == "status"

    def test_事件类型可被json序列化(self):
        payload = {"type": EventType.ANSWER}
        assert json.dumps(payload) == '{"type": "answer"}'

    def test_事件类型集合是封闭的(self):
        """新增事件类型必须是有意识的决定，防止拼错名字静默失效。"""
        assert {e.value for e in EventType} == {
            "user_input",
            "thought",
            "action",
            "tool_call",
            "tool_result",
            "answer",
            "error",
            "notice",
            "status",
            "stream_reset",
        }


class TestAgentEvent:
    def test_默认值(self):
        event = AgentEvent(type=EventType.ANSWER)
        assert event.text == ""
        assert event.meta == {}
        assert event.stream_id is None
        assert event.final is False

    def test_meta_默认不共享(self):
        """两个事件不能共用同一个 dict —— 否则会互相污染。"""
        a = AgentEvent(type=EventType.ANSWER)
        b = AgentEvent(type=EventType.ANSWER)
        a.meta["x"] = 1
        assert b.meta == {}

    def test_with_meta_返回新对象且不修改自身(self):
        event = AgentEvent(type=EventType.TOOL_RESULT, text="ok")
        updated = event.with_meta(tool_name="search", duration_ms=12.5)

        assert event.meta == {}                      # 原对象没被改
        assert updated.meta == {"tool_name": "search", "duration_ms": 12.5}
        assert updated.text == "ok"
        assert updated.type is EventType.TOOL_RESULT

    def test_with_meta_会覆盖同名键(self):
        event = AgentEvent(type=EventType.TOOL_CALL, meta={META_TOOL_NAME: "old"})
        updated = event.with_meta(**{META_TOOL_NAME: "new"})
        assert updated.meta[META_TOOL_NAME] == "new"

    def test_with_meta_保留流式字段(self):
        event = AgentEvent(type=EventType.THOUGHT, stream_id="thought:1", final=True)
        updated = event.with_meta(step=1)
        assert updated.stream_id == "thought:1"
        assert updated.final is True

    def test_slots_禁止随意加属性(self):
        """slots=True 意味着拼错的属性名会直接报错，而不是静默存进去。"""
        event = AgentEvent(type=EventType.ANSWER)
        with pytest.raises(AttributeError):
            event.nonexistent_field = "x"


class TestMetaConstants:
    def test_常量值稳定(self):
        assert META_TOOL_NAME == "tool_name"
        assert META_ARGUMENTS == "arguments"
        assert META_DURATION_MS == "duration_ms"
        assert META_ERROR_KIND == "error_kind"
        assert META_STEP == "step"
        assert META_MODEL == "model"
        assert META_OK == "ok"
        assert META_TITLE == "title"

    def test_常量之间不重复(self):
        values = [
            META_TOOL_NAME, META_ARGUMENTS, META_DURATION_MS, META_ERROR_KIND,
            META_STEP, META_MODEL, META_OK, META_TITLE,
        ]
        assert len(values) == len(set(values))


class TestCoreLayerPurity:
    def test_契约层不依赖任何框架(self):
        """src.core.events 只能依赖标准库。

        这条约束是整个架构的地基：一旦 core 引入 rich/agent，
        业务层和展示层就再也不能各自独立。

        注意：只匹配「真正的 import 语句」，不能全文搜子串 ——
        否则文档里解释「本层不 import rich」这句话本身就会误报。
        """
        import re

        import src.core.events as module

        source = module.__file__
        with open(source, encoding="utf-8") as fh:
            text = fh.read()

        forbidden = re.compile(
            r"^\s*(?:from|import)\s+(?:rich|textual|src\.(?:agent|ui|llm|cli|function_call|memory))\b",
            re.MULTILINE,
        )
        offenders = forbidden.findall(text)
        assert not offenders, f"契约层不应导入框架/业务层: {offenders}"
