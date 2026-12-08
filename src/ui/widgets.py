"""
**富组件**：把事件变成好看的可视单元。

全部是「纯函数 → RenderableType」，不做 IO。这样组件可以独立测试，
也可以被 Textual 实现复用（Textual 能直接吃 Rich 的 Renderable）。
"""
from __future__ import annotations

import json
from typing import Any

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from src.core.events import (
    META_ARGUMENTS,
    META_DURATION_MS,
    META_ERROR_KIND,
    META_OK,
    META_TOOL_NAME,
    AgentEvent,
    EventType,
)
from src.ui.theme import Theme


def user_message(text: str) -> Panel:
    """用户提问：右对齐感的青色面板。"""
    body = Text(text.strip(), style=Theme.USER)
    return Panel(body, border_style=Theme.PANEL_BORDER, title="你", title_align="left")


def assistant_message(text: str) -> Panel:
    """最终答案：最显眼的面板，浅边框。"""
    body = Text(text.strip())
    return Panel(body, border_style="green", title="Agent", title_align="left")


def thought_block(text: str) -> RenderableType:
    """思考过程：压暗单行摘要（带 💭 标记）。

    为什么要折叠：
        思考过程通常又长又啰嗦，占满屏幕会把真正的答案挤下去，
        但完全隐藏又会让用户不知道 Agent 到底干了什么。
    折中：默认一行摘要 + 明确的展开提示。

    为什么要加 💭 标记：
        思考是「过程」，答案是「结果」。两者如果都只是灰色文字，
        用户很难一眼分清哪句才是 Agent 给他的正式回答。
        加个前缀标记就能明确区分。

    为什么要去掉「前 80 字截断」：
        截断会让思考内容在屏幕上前后对不上（流式刷新时先显示前半段，固化后突然变成另一句话），观感上像是内容在变。思考本身是 dim 的，不会喧宾夺主，保持完整更稳。
    """
    collapsed = text.strip().replace("\n", " ")
    if not collapsed:
        return Text("")
    return Text(f"💭 {collapsed}", style=Theme.THOUGHT)


def action_block(text: str) -> RenderableType:
    """ReAct 的 Action 行。"""
    return Text(f"🎬 {text.strip()}", style=Theme.ACTION)


def _pretty_json(payload: Any) -> str:
    """把工具参数排版成多行 JSON；排不了就退回 str()。"""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (json.JSONDecodeError, TypeError):
            return payload
    try:
        return json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(payload)


def tool_call_card(event: AgentEvent) -> Panel:
    """工具调用卡片：工具名 + 参数 + （执行完后）耗时与状态与结果。

    调用中和调用完成是同一张卡：调用时先渲染一次，
    拿到结果后用同一张卡的内容刷新（Rich 的 Live 会原地替换）。
    """
    tool_name = str(event.meta.get(META_TOOL_NAME, "tool"))
    arguments = event.meta.get(META_ARGUMENTS)

    header = Text()
    header.append("🔧 ", style=Theme.TOOL_NAME)
    header.append(tool_name, style=Theme.TOOL_NAME)

    body_parts: list[RenderableType] = [header]

    if arguments is not None:
        body_parts.append(Text(_pretty_json(arguments), style=Theme.TOOL_ARG))

    # 结果回填：成功 / 失败 / 耗时
    result_meta = event.meta
    if META_OK in result_meta or META_DURATION_MS in result_meta or META_ERROR_KIND in result_meta:
        status_table = Table.grid(padding=(0, 1))
        status_table.add_column(justify="right", style=Theme.LABEL)
        status_table.add_column()

        if META_ERROR_KIND in result_meta:
            status_table.add_row("状态", Text("✘ 失败", style=Theme.TOOL_FAIL))
            status_table.add_row("错误", Text(str(result_meta[META_ERROR_KIND]), style=Theme.TOOL_FAIL))
        elif result_meta.get(META_OK):
            status_table.add_row("状态", Text("✔ 成功", style=Theme.TOOL_OK))

        if META_DURATION_MS in result_meta:
            status_table.add_row("耗时", Text(f"{result_meta[META_DURATION_MS]:.0f} ms"))

        body_parts.append(status_table)

    # 执行完就把结果也填进这张卡
    if event.text.strip():
        body_parts.append(tool_result_block(event.text))

    return Panel(
        Group(*body_parts),
        border_style=Theme.PANEL_BORDER,
        title=tool_name,
        title_align="left",
    )


def tool_result_block(text: str) -> RenderableType:
    """工具返回的原始结果（JSON）。用 Syntax 做语法高亮。"""
    body = text.strip()
    if not body:
        return Text("(空结果)", style=Theme.NOTICE)
    try:
        json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return Text(body)
    return Syntax(body, "json", theme="monokai", word_wrap=True, background_color="default")


def tool_result_card(event: AgentEvent) -> Panel:
    """工具执行结果卡：状态（成功/失败）+ 耗时 + 返回内容。

    与 ``tool_call_card`` 配对：调用时先出一张卡（只有参数），
    执行完用这张卡把状态和结果补齐 —— 视觉上是「同一张卡被填满」，
    而不是多出一张卡。
    """
    tool_name = str(event.meta.get(META_TOOL_NAME, "tool"))

    status_table = Table.grid(padding=(0, 1))
    status_table.add_column(justify="right", style=Theme.LABEL)
    status_table.add_column()

    error_kind = event.meta.get(META_ERROR_KIND)
    if error_kind:
        status_table.add_row("状态", Text("✘ 失败", style=Theme.TOOL_FAIL))
        status_table.add_row("错误", Text(str(error_kind), style=Theme.TOOL_FAIL))
    elif event.meta.get(META_OK):
        status_table.add_row("状态", Text("✔ 成功", style=Theme.TOOL_OK))

    duration = event.meta.get(META_DURATION_MS)
    if duration is not None:
        status_table.add_row("耗时", Text(f"{float(duration):.0f} ms"))

    body_parts: list[RenderableType] = [status_table]
    result = tool_result_block(event.text)
    body_parts.append(result)

    return Panel(
        Group(*body_parts),
        border_style=Theme.PANEL_BORDER,
        title=tool_name,
        title_align="left",
    )


def error_block(text: str, kind: str | None = None) -> Panel:
    """错误面板。"""
    body = Text(text.strip(), style=Theme.ERROR)
    if kind:
        body = Text(f"[{kind}] ", style=Theme.TOOL_FAIL) + body
    return Panel(body, border_style="red", title="错误", title_align="left")


def notice_block(text: str) -> RenderableType:
    """流程提示。"""
    return Text(f"ℹ {text.strip()}", style=Theme.NOTICE)


def status_block(text: str) -> RenderableType:
    """状态栏瞬时消息。"""
    return Text(text.strip(), style=Theme.STATUS)


def separator() -> Rule:
    """会话分隔线。"""
    return Rule(style=Theme.RULE)


def event_to_renderable(event: AgentEvent) -> RenderableType | None:
    """把单个事件映射成可视单元。

    返回 None 表示「这个事件不需要单独画」（比如还没终结的流式分片，
    由 RichRenderer 用 Live 统一处理）。
    """
    if event.type is EventType.USER_INPUT:
        return user_message(event.text)
    if event.type is EventType.STREAM_RESET:
        # 「本轮重来」是给 UI 的指令，不是内容 —— 不画任何东西
        return None
    if event.type is EventType.ANSWER:
        return assistant_message(event.text)
    if event.type is EventType.THOUGHT:
        return thought_block(event.text)
    if event.type is EventType.ACTION:
        return action_block(event.text)
    if event.type is EventType.TOOL_CALL:
        return tool_call_card(event)
    if event.type is EventType.TOOL_RESULT:
        # 带状态元信息（成功/失败/耗时）时画成完整的结果卡；
        # 否则只画原始返回值。
        if META_OK in event.meta or META_ERROR_KIND in event.meta or META_DURATION_MS in event.meta:
            return tool_result_card(event)
        return tool_result_block(event.text)
    if event.type is EventType.ERROR:
        return error_block(event.text, event.meta.get(META_ERROR_KIND))
    if event.type is EventType.NOTICE:
        return notice_block(event.text)
    if event.type is EventType.STATUS:
        return status_block(event.text)
    return None


__all__ = [
    "user_message",
    "assistant_message",
    "thought_block",
    "action_block",
    "tool_call_card",
    "tool_result_block",
    "tool_result_card",
    "error_block",
    "notice_block",
    "status_block",
    "separator",
    "event_to_renderable",
]
