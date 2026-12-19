"""
Function Call 模式的终端入口。

    python -m src.cli.fun_call_app

与 src/cli/react_app.py 结构完全一致 —— 只有 Agent 类型不同。
这正是「组合根」的价值：交互循环只有一份，换模式只换一行组装代码。
"""
from __future__ import annotations

from src.agent.fun_call import FunctionCall
from src.cli.app import ChatApp
from src.llm import LLM
from src.ui.renderer import Renderer
from src.ui.rich_renderer import RichRenderer
import asyncio


def build_renderer() -> Renderer:
    """组装展示层实现。唯一绑定 UI 库的地方。"""
    return RichRenderer()


def build_agent(renderer: Renderer) -> FunctionCall:
    """组装业务层，把 renderer 的 emit 作为事件出口注入。"""
    llm = LLM(event_sink=renderer.emit)
    return FunctionCall(llm, max_steps=15, event_sink=renderer.emit)


async def main() -> int:
    """程序入口。

    Ctrl-C / Ctrl-D 都是**正常退出方式**，不该看到 traceback，
    所以在这一层兜住：返回 130（被 Ctrl-C 中断，符合 shell 惯例）或 0。
    """
    renderer = build_renderer()
    agent = build_agent(renderer)
    try:
        await ChatApp(agent, renderer).run()
    except KeyboardInterrupt:
        return 130
    except EOFError:
        return 0
    return 0

def run_app() -> int:
    return asyncio.run(main())

if __name__ == "__main__":
    raise SystemExit(run_app())
