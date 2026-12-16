"""Minimal FastAPI adapter that exposes the ReAct Agent to a web frontend.

Design notes
------------
* One ``ReActAgent`` per browser conversation (session).  Each session gets its
    own ``LongTermMemory`` file so web chats never read or write the CLI's
    ``memory/memory.json``.
* The Agent / LLM calls are blocking (sync OpenAI client + sync tools).  Every
    user message runs on a dedicated worker thread with its own event loop; the
    worker never blocks the HTTP event loop.
* ``POST /api/sessions/{id}/messages`` answers with Server-Sent Events.  Each
    SSE ``data:`` payload is a JSON frame:
        {"type": "event", "event": {type, text, meta, stream_id, final}}
        {"type": "done", "answer": "..."}          # terminal
        {"type": "error", "message": "..."}        # terminal
        {"type": "canceled"}                       # terminal (session deleted)
    Events mirror :class:`src.core.events.AgentEvent` one-to-one so the frontend
    can apply the same stream_id / final / stream_reset rules as the Rich UI.
* Sessions live in process memory.  Deleting a session (or deleting it while a
    turn is still running) removes its memory file as soon as it is safe.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.agent import ReActAgent
from src.agent.base import EventSink
from src.core.events import AgentEvent
from src.llm import LLM
from src.memory import LongTermMemory

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MEMORY_DIR = "memory/web"
_DEFAULT_MAX_STEPS = 15
_MAX_MESSAGE_LENGTH = 8000
_HEARTBEAT_SECONDS = 15.0
_TERMINAL_FRAMES = frozenset({"done", "error", "canceled"})
_SECRET_PATTERN = re.compile(r"(sk-[A-Za-z0-9_\-]{4,}|Bearer\s+\S+)", re.IGNORECASE)

Frame = dict[str, Any]


class AgentLike(Protocol):
    async def run(self, question: str) -> str: ...


# (event_sink, session_id) -> agent
AgentFactory = Callable[[EventSink, str], AgentLike]


class MessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=_MAX_MESSAGE_LENGTH)

    @field_validator("content", mode="before")
    @classmethod
    def _strip_content(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("消息不能为空")
        return value


@dataclass
class _Session:
    id: str
    created_at: float
    agent: AgentLike | None = None
    busy: bool = False
    closed: bool = False
    turns: int = 0
    queue: asyncio.Queue[Frame] | None = None
    loop: asyncio.AbstractEventLoop | None = None


def _encode_frame(frame: Frame) -> str:
    """Serialize one frame as a single SSE event (JSON keeps newlines escaped)."""
    payload = json.dumps(frame, ensure_ascii=False, separators=(",", ":"), default=str)
    return f"data: {payload}\n\n"


def _encode_agent_event(event: AgentEvent) -> Frame:
    event_type = getattr(event.type, "value", str(event.type))
    return {
        "type": "event",
        "event": {
            "type": event_type,
            "text": event.text,
            "meta": event.meta,
            "stream_id": event.stream_id,
            "final": event.final,
        },
    }


def _redact(text: str) -> str:
    return _SECRET_PATTERN.sub("***", text)


def create_app(
    *,
    agent_factory: AgentFactory | None = None,
    memory_dir: str = _DEFAULT_MEMORY_DIR,
    max_steps: int = _DEFAULT_MAX_STEPS,
    static_dir: str | Path | None = None,
) -> FastAPI:
    """Build the web adapter.

    :param agent_factory: optional DI hook used by tests; defaults to building a
        real ``ReActAgent`` with ``LLM`` and a per-session ``LongTermMemory``.
    :param memory_dir: directory (relative to cwd or absolute) for per-session
        memory JSON files.  Never the CLI's ``memory/memory.json``.
    :param max_steps: ReAct step budget for web sessions.
    :param static_dir: built frontend directory.  Defaults to ``frontend/dist``
        and is mounted only when it contains ``index.html``.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    app = FastAPI(title="Agent Web Adapter", version="0.1.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
    sessions: dict[str, _Session] = {}

    def memory_file(session_id: str) -> Path:
        return Path(memory_dir) / f"{session_id}.json"

    def remove_memory_file(session_id: str) -> None:
        try:
            memory_file(session_id).unlink()
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Failed to remove memory file for session %s", session_id, exc_info=True)

    def default_agent_factory(sink: EventSink, session_id: str) -> AgentLike:
        memory = LongTermMemory(dir_name=memory_dir, file_name=f"{session_id}.json")
        llm = LLM(event_sink=sink)
        return ReActAgent(llm, max_steps=max_steps, event_sink=sink, long_term_memory=memory)

    @app.get("/api/health")
    async def health() -> Frame:
        return {"status": "ok", "active_sessions": len(sessions)}

    @app.post("/api/sessions", status_code=201)
    async def create_session() -> Frame:
        session_id = uuid.uuid4().hex[:12]
        while session_id in sessions:
            session_id = uuid.uuid4().hex[:12]

        session = _Session(id=session_id, created_at=time.time())

        def sink(event: AgentEvent) -> None:
            # Events emitted before the first message (e.g. "fresh memory file
            # does not exist" during Agent.__init__) have no queue and are
            # dropped.  After the queue is cleared, late events are dropped too.
            queue = session.queue
            target_loop = session.loop
            if queue is None or target_loop is None or session.closed:
                return
            if target_loop.is_closed():
                return
            try:
                target_loop.call_soon_threadsafe(queue.put_nowait, _encode_agent_event(event))
            except RuntimeError:
                # The HTTP event loop closed while the worker was still emitting.
                pass

        try:
            factory = default_agent_factory if agent_factory is None else agent_factory
            agent = factory(sink, session_id)
        except Exception as exc:  # noqa: BLE001 - surface a clean 503, keep secrets server-side
            logger.exception("Failed to initialize agent session %s", session_id)
            remove_memory_file(session_id)
            raise HTTPException(
                status_code=503,
                detail=f"无法初始化 Agent 会话（{type(exc).__name__}）：请检查服务端模型配置与日志。",
            ) from exc

        session.agent = agent
        sessions[session_id] = session
        return {"id": session_id}

    @app.post("/api/sessions/{session_id}/messages")
    async def send_message(session_id: str, request: MessageRequest) -> StreamingResponse:
        session = sessions.get(session_id)
        if session is None or session.closed:
            raise HTTPException(status_code=404, detail="会话不存在或已过期，请新建对话")
        if session.busy:
            raise HTTPException(status_code=409, detail="上一条消息仍在处理中，请等待完成后再发送")
        if session.agent is None:
            raise HTTPException(status_code=500, detail="会话尚未初始化完成")

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Frame] = asyncio.Queue()
        session.busy = True
        session.queue = queue
        session.loop = loop
        question = request.content
        agent = session.agent

        def worker() -> None:
            terminal: Frame | None = None
            try:
                answer = asyncio.run(agent.run(question))
                terminal = {"type": "done", "answer": answer if isinstance(answer, str) else str(answer or "")}
            except Exception as exc:  # noqa: BLE001 - report to the client as a terminal frame
                logger.exception("Agent run failed for session %s", session_id)
                terminal = {"type": "error", "message": f"Agent 运行失败：{type(exc).__name__}: {_redact(str(exc))}"}

            def finish() -> None:
                session.busy = False
                session.turns += 1
                # Session was deleted while this turn was in flight: the
                # DELETE handler already dropped its queue; just clean up.
                if session.closed or sessions.get(session_id) is not session:
                    remove_memory_file(session_id)
                    return
                session.queue = None
                session.loop = None
                queue.put_nowait(terminal or {"type": "done", "answer": ""})

            try:
                loop.call_soon_threadsafe(finish)
            except RuntimeError:
                # The HTTP event loop is gone (server shutdown).
                if session.closed:
                    remove_memory_file(session_id)

        try:
            threading.Thread(
                target=worker,
                name=f"agent-session-{session_id}",
                daemon=True,
            ).start()
        except Exception as exc:  # noqa: BLE001
            session.busy = False
            session.queue = None
            session.loop = None
            logger.exception("Failed to start worker thread for session %s", session_id)
            raise HTTPException(status_code=500, detail="无法启动 Agent 工作线程") from exc

        async def event_stream():
            yield ": connected\n\n"
            while True:
                try:
                    frame = await asyncio.wait_for(queue.get(), timeout=_HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield _encode_frame(frame)
                if frame.get("type") in _TERMINAL_FRAMES:
                    break

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    @app.delete("/api/sessions/{session_id}", status_code=204)
    async def delete_session(session_id: str) -> Response:
        session = sessions.pop(session_id, None)
        if session is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        session.closed = True
        queue = session.queue
        session.queue = None
        session.loop = None
        if not session.busy:
            remove_memory_file(session_id)
        elif queue is not None:
            # Wake a connected stream so it ends promptly; the worker thread
            # keeps its own session reference and removes the memory file when
            # the in-flight turn finishes.
            queue.put_nowait({"type": "canceled"})
        return Response(status_code=204)

    static_root = Path(static_dir) if static_dir is not None else _PROJECT_ROOT / "frontend" / "dist"
    if static_root.is_dir() and (static_root / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(static_root), html=True), name="frontend")

    return app


app = create_app()
