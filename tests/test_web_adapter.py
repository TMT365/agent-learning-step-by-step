"""Tests for the minimal FastAPI web adapter (src/web/app.py)."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import src.web.app as web_app
from src.core.events import AgentEvent, EventType
from src.memory import LongTermMemory
from src.web.app import create_app


def parse_sse(body: str) -> list[dict]:
    """Extract JSON frames from an SSE body (comments/heartbeats are ignored)."""
    frames: list[dict] = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        data_lines = [line[5:].lstrip() for line in block.split("\n") if line.startswith("data:")]
        if data_lines:
            frames.append(json.loads("\n".join(data_lines)))
    return frames


class RecordingAgent:
    """Fake agent: emits nothing by default, can be gated to test busy state."""

    def __init__(self, sink, session_id: str):
        self.sink = sink
        self.session_id = session_id
        self.questions: list[str] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.gate = False

    async def run(self, question: str) -> str:
        self.questions.append(question)
        self.started.set()
        if self.gate:
            await asyncio.to_thread(self.release.wait, 5.0)
        self.sink(AgentEvent(type=EventType.ANSWER, text="ok", stream_id="answer:1", final=True, meta={"step": 1}))
        return "ok"


@pytest.fixture
def harness(tmp_path):
    agents: list[RecordingAgent] = []

    def factory(sink, session_id: str):
        agent = RecordingAgent(sink, session_id)
        agents.append(agent)
        return agent

    app = create_app(
        agent_factory=factory,
        memory_dir=str(tmp_path / "mem"),
        static_dir=tmp_path / "no-such-dist",
    )
    return SimpleNamespace(app=app, agents=agents, tmp_path=tmp_path)


@pytest.fixture
async def client(harness):
    transport = httpx.ASGITransport(app=harness.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c


async def new_session(client: httpx.AsyncClient) -> str:
    resp = await client.post("/api/sessions")
    assert resp.status_code == 201, resp.text
    sid = resp.json()["id"]
    assert isinstance(sid, str) and len(sid) == 12
    return sid


async def test_health_and_create_sessions_are_isolated(harness, client):
    health = await client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "active_sessions": 0}

    sid_a = await new_session(client)
    sid_b = await new_session(client)
    assert sid_a != sid_b
    assert len(harness.agents) == 2
    agent_a, agent_b = harness.agents
    assert agent_a.session_id == sid_a and agent_b.session_id == sid_b
    assert agent_a.sink is not agent_b.sink

    assert (await client.get("/api/health")).json()["active_sessions"] == 2


async def test_stream_frames_mirror_agent_events(tmp_path):
    captured = {}

    class ScriptedAgent:
        async def run(self, question: str) -> str:
            captured["question"] = question
            sink = captured["sink"]

            def emit(event_type, text="", *, stream_id=None, final=False, **meta):
                sink(AgentEvent(type=event_type, text=text, stream_id=stream_id, final=final, meta=meta))

            emit(EventType.STATUS, "正在调用 demo 模型...", model="demo")
            emit(EventType.THOUGHT, "先想", stream_id="thought:1")
            emit(EventType.THOUGHT, "一想", stream_id="thought:1")
            emit(EventType.THOUGHT, "先想一想", stream_id="thought:1", final=True, step=1)
            emit(EventType.TOOL_CALL, stream_id="tool:get_weather:1", tool_name="get_weather", arguments='{"city":"上海"}')
            emit(
                EventType.TOOL_RESULT,
                "晴 26°C",
                stream_id="tool:get_weather:1",
                final=True,
                tool_name="get_weather",
                ok=True,
                duration_ms=12,
            )
            emit(EventType.ANSWER, "上海晴，26°C。", stream_id="answer:1", final=True, step=1)
            return "上海晴，26°C。"

    def factory(sink, session_id):
        captured["sink"] = sink
        return ScriptedAgent()

    app = create_app(agent_factory=factory, memory_dir=str(tmp_path / "mem"), static_dir=tmp_path / "none")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        sid = await new_session(client)
        resp = await client.post(f"/api/sessions/{sid}/messages", json={"content": "  你好  "})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache, no-transform"
    assert captured["question"] == "你好", "content should be trimmed before reaching the agent"

    # Raw SSE framing: comment preamble + one `data: ` line per frame, blank-line separated.
    raw = resp.text
    assert raw.startswith(": connected\n\n")
    assert "上海晴，26°C。" in raw, "SSE JSON should keep readable UTF-8, not \\u escapes"
    data_blocks = [b for b in raw.split("\n\n") if b.startswith("data: ")]
    assert len(data_blocks) == 8
    assert all("\n" not in block for block in data_blocks), "each frame must stay on one data line"

    frames = parse_sse(raw)
    assert [f["type"] for f in frames] == ["event"] * 7 + ["done"]
    events = [f["event"] for f in frames[:-1]]
    assert set(events[0]) == {"type", "text", "meta", "stream_id", "final"}
    assert events[0] == {
        "type": "status",
        "text": "正在调用 demo 模型...",
        "meta": {"model": "demo"},
        "stream_id": None,
        "final": False,
    }
    assert [e["text"] for e in events[1:4]] == ["先想", "一想", "先想一想"]
    assert [e["final"] for e in events[1:4]] == [False, False, True]
    assert events[3]["stream_id"] == "thought:1" and events[3]["meta"] == {"step": 1}

    call, result = events[4], events[5]
    assert call["type"] == "tool_call" and call["final"] is False
    assert call["meta"] == {"tool_name": "get_weather", "arguments": '{"city":"上海"}'}
    assert result["type"] == "tool_result" and result["final"] is True
    assert result["stream_id"] == call["stream_id"]
    assert result["text"] == "晴 26°C"
    assert result["meta"] == {"tool_name": "get_weather", "ok": True, "duration_ms": 12}

    assert events[6] == {
        "type": "answer",
        "text": "上海晴，26°C。",
        "meta": {"step": 1},
        "stream_id": "answer:1",
        "final": True,
    }
    assert frames[-1] == {"type": "done", "answer": "上海晴，26°C。"}


async def test_validation_and_unknown_session(harness, client):
    sid = await new_session(client)
    agent = harness.agents[0]
    url = f"/api/sessions/{sid}/messages"

    for payload in ({"content": "   "}, {"content": ""}, {"content": "x" * 8001}, {}, {"content": 123}):
        resp = await client.post(url, json=payload)
        assert resp.status_code == 422, (payload, resp.text)
    assert agent.questions == [], "invalid requests must never reach the agent"

    resp = await client.post("/api/sessions/does-not-exist/messages", json={"content": "你好"})
    assert resp.status_code == 404
    assert "会话不存在" in resp.json()["detail"]

    # Boundary length is accepted.
    resp = await client.post(url, json={"content": "x" * 8000})
    assert resp.status_code == 200
    assert parse_sse(resp.text)[-1] == {"type": "done", "answer": "ok"}
    assert len(agent.questions[0]) == 8000


async def test_busy_conflict_is_per_session_and_recovers(harness, client):
    sid_a = await new_session(client)
    sid_b = await new_session(client)
    agent_a, agent_b = harness.agents
    agent_a.gate = True

    first_task = asyncio.create_task(client.post(f"/api/sessions/{sid_a}/messages", json={"content": "第一条"}))
    try:
        assert await asyncio.to_thread(agent_a.started.wait, 2.0), "worker did not start"
        conflict = await client.post(f"/api/sessions/{sid_a}/messages", json={"content": "第二条"})
        assert conflict.status_code == 409
        assert "处理中" in conflict.json()["detail"]
        assert agent_a.questions == ["第一条"], "busy rejection must not start a second run"

        # Another session proceeds independently while session A is blocked.
        other = await client.post(f"/api/sessions/{sid_b}/messages", json={"content": "别的会话"})
        assert other.status_code == 200
        assert parse_sse(other.text)[-1] == {"type": "done", "answer": "ok"}
        assert agent_b.questions == ["别的会话"]
    finally:
        agent_a.release.set()

    first = await first_task
    assert first.status_code == 200
    frames = parse_sse(first.text)
    assert frames[0]["event"]["type"] == "answer"
    assert frames[-1] == {"type": "done", "answer": "ok"}

    # Same session accepts the next turn once the worker finished.
    agent_a.gate = False
    again = await client.post(f"/api/sessions/{sid_a}/messages", json={"content": "第三条"})
    assert again.status_code == 200
    assert parse_sse(again.text)[-1] == {"type": "done", "answer": "ok"}
    assert agent_a.questions == ["第一条", "第三条"]


async def test_agent_exception_becomes_error_frame_and_session_recovers(tmp_path):
    class FlakyAgent:
        def __init__(self, sink):
            self.sink = sink
            self.calls = 0

        async def run(self, question: str) -> str:
            self.calls += 1
            if self.calls == 1:
                self.sink(AgentEvent(type=EventType.THOUGHT, text="开始分析", stream_id="thought:1"))
                raise RuntimeError("boom sk-abcdef1234567890")
            return "恢复正常"

    app = create_app(
        agent_factory=lambda sink, sid: FlakyAgent(sink),
        memory_dir=str(tmp_path / "mem"),
        static_dir=tmp_path / "none",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        sid = await new_session(client)
        first = await client.post(f"/api/sessions/{sid}/messages", json={"content": "会失败"})
        assert first.status_code == 200
        frames = parse_sse(first.text)
        assert [f["type"] for f in frames] == ["event", "error"]
        assert frames[0]["event"]["type"] == "thought"
        assert "RuntimeError" in frames[1]["message"] and "boom" in frames[1]["message"]
        assert "sk-abcdef1234567890" not in frames[1]["message"], "API keys must not leak into error frames"
        assert "***" in frames[1]["message"]

        second = await client.post(f"/api/sessions/{sid}/messages", json={"content": "再试一次"})
        assert second.status_code == 200
        assert parse_sse(second.text)[-1] == {"type": "done", "answer": "恢复正常"}


async def test_session_creation_failure_returns_503_without_leaking_details(tmp_path):
    def broken_factory(sink, sid):
        raise ValueError("missing config sk-secret-value-123456")

    app = create_app(
        agent_factory=broken_factory,
        memory_dir=str(tmp_path / "mem"),
        static_dir=tmp_path / "none",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post("/api/sessions")
        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert "无法初始化 Agent 会话" in detail
        assert "sk-secret-value" not in resp.text
        assert (await client.get("/api/health")).json()["active_sessions"] == 0


async def test_delete_session_when_idle_and_unknown(tmp_path):
    agents: list[RecordingAgent] = []

    def factory(sink, sid):
        agent = RecordingAgent(sink, sid)
        agents.append(agent)
        return agent

    mem_dir = tmp_path / "mem"
    app = create_app(agent_factory=factory, memory_dir=str(mem_dir), static_dir=tmp_path / "none")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        sid = await new_session(client)
        mem_dir.mkdir(parents=True, exist_ok=True)
        memory_path = mem_dir / f"{sid}.json"
        memory_path.write_text("[]", encoding="utf-8")

        resp = await client.delete(f"/api/sessions/{sid}")
        assert resp.status_code == 204
        assert resp.content == b""
        assert not memory_path.exists(), "idle session deletion must clean its memory file"
        assert (await client.get("/api/health")).json()["active_sessions"] == 0

        # Deleted session is unusable and cannot be deleted twice.
        assert (await client.post(f"/api/sessions/{sid}/messages", json={"content": "hi"})).status_code == 404
        assert (await client.delete(f"/api/sessions/{sid}")).status_code == 404
        assert agents[0].questions == []


async def test_delete_session_while_busy_cancels_stream_and_cleans_file_later(tmp_path):
    agents: list[RecordingAgent] = []

    def factory(sink, sid):
        agent = RecordingAgent(sink, sid)
        agents.append(agent)
        return agent

    mem_dir = tmp_path / "mem"
    app = create_app(agent_factory=factory, memory_dir=str(mem_dir), static_dir=tmp_path / "none")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        sid = await new_session(client)
        agent = agents[0]
        agent.gate = True
        mem_dir.mkdir(parents=True, exist_ok=True)
        memory_path = mem_dir / f"{sid}.json"
        memory_path.write_text("[]", encoding="utf-8")

        stream_task = asyncio.create_task(client.post(f"/api/sessions/{sid}/messages", json={"content": "慢问题"}))
        try:
            assert await asyncio.to_thread(agent.started.wait, 2.0)
            deleted = await client.delete(f"/api/sessions/{sid}")
            assert deleted.status_code == 204

            # Connected stream is woken with a canceled terminal frame.
            stream_resp = await asyncio.wait_for(stream_task, timeout=3.0)
            assert stream_resp.status_code == 200
            frames = parse_sse(stream_resp.text)
            assert frames[-1] == {"type": "canceled"}
            assert "done" not in [f["type"] for f in frames]

            assert (await client.get("/api/health")).json()["active_sessions"] == 0
            assert (await client.post(f"/api/sessions/{sid}/messages", json={"content": "再问"})).status_code == 404
            # Worker still holds the session; the file must survive until it exits.
            assert memory_path.exists()
        finally:
            agent.release.set()

        # After the in-flight turn finishes, the worker removes the file itself.
        deadline = time.monotonic() + 3.0
        while memory_path.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert not memory_path.exists(), "worker should clean up the deleted session's memory file"


async def test_default_factory_wires_llm_agent_and_private_memory(tmp_path, monkeypatch):
    created: list[SimpleNamespace] = []

    class DummyLLM:
        def __init__(self, event_sink=None):
            self.event_sink = event_sink

    class DummyAgent:
        def __init__(self, client, max_steps=5, max_retry_count=3, history_turns=10, event_sink=None, long_term_memory=None):
            self.client = client
            self.max_steps = max_steps
            self.max_retry_count = max_retry_count
            self.history_turns = history_turns
            self.event_sink = event_sink
            self.long_term_memory = long_term_memory
            created.append(SimpleNamespace(**locals()))

        async def run(self, question: str) -> str:
            return "dummy answer"

    monkeypatch.setattr(web_app, "LLM", DummyLLM)
    monkeypatch.setattr(web_app, "ReActAgent", DummyAgent)

    mem_dir = tmp_path / "web-memory"
    app = create_app(memory_dir=str(mem_dir), static_dir=tmp_path / "none")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        sid_a = await new_session(client)
        sid_b = await new_session(client)
        assert len(created) == 2
        for sid, item in zip((sid_a, sid_b), created):
            assert isinstance(item.long_term_memory, LongTermMemory)
            assert Path(item.long_term_memory.file_path) == mem_dir / f"{sid}.json"
            assert Path(item.long_term_memory.file_path) != (Path.cwd() / "memory" / "memory.json").resolve()
            assert item.max_steps == 15
            assert item.event_sink is item.client.event_sink
            assert item.event_sink is not None
        assert created[0].long_term_memory is not created[1].long_term_memory
        assert created[0].long_term_memory.file_path != created[1].long_term_memory.file_path

        resp = await client.post(f"/api/sessions/{sid_a}/messages", json={"content": "hi"})
        assert resp.status_code == 200
        assert parse_sse(resp.text)[-1] == {"type": "done", "answer": "dummy answer"}

        # Deleting the session removes the default memory file.
        mem_file = Path(created[0].long_term_memory.file_path)
        mem_file.write_text("[]", encoding="utf-8")
        assert (await client.delete(f"/api/sessions/{sid_a}")).status_code == 204
        assert not mem_file.exists()
        assert Path(created[1].long_term_memory.file_path).parent.exists()


def test_react_agent_accepts_injected_long_term_memory_without_touching_cli_memory(tmp_path, monkeypatch):
    from src.agent.react import ReActAgent

    # Memory() loads the tiktoken gpt-4o encoding (which may need a network
    # download); stub only that short-term memory so this wiring test is hermetic.
    class DummyMemory:
        def __init__(self, system_prompt, capacity):
            self.system_prompt = system_prompt
            self.capacity = capacity

    monkeypatch.setattr("src.agent.react.Memory", DummyMemory)

    default_path = Path.cwd() / "memory" / "memory.json"
    default_before = default_path.stat().st_mtime_ns if default_path.exists() else None

    injected = LongTermMemory(dir_name=str(tmp_path / "injected"), file_name="session.json")
    agent = ReActAgent(object(), event_sink=None, long_term_memory=injected)

    assert agent._long_memory is injected
    assert agent._history == []
    assert Path(injected.file_path) == tmp_path / "injected" / "session.json"

    default_after = default_path.stat().st_mtime_ns if default_path.exists() else None
    assert default_after == default_before, "injected memory must replace, not touch, the CLI's default file"
