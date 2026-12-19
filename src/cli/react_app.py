"""
ReAct 模式的终端入口。

    python -m src.cli.react_app

这一层做**依赖注入**：把 RichRenderer 的 emit 方法作为 event_sink
注入 LLM 和 ReActAgent，业务层因此完全不需要知道 rich 的存在。

要换 UI 库（Textual / 自研 TUI），只需要改这一个文件里的
``build_renderer()``，其余代码一行不动。
"""
from __future__ import annotations

from src.agent.react import ReActAgent
from src.cli.app import ChatApp
from src.llm import LLM
from src.ui.renderer import Renderer
from src.ui.rich_renderer import RichRenderer
import asyncio


def build_renderer() -> Renderer:
    """组装展示层实现。

    这是整个项目里**唯一**绑定 UI 库的地方。
    将来接 Textual，只需在这里 return TextualRenderer()。
    """
    return RichRenderer()


def build_agent(renderer: Renderer) -> ReActAgent:
    """组装业务层，把 renderer 的 emit 作为事件出口注入。"""
    llm = LLM(event_sink=renderer.emit)
    return ReActAgent(llm, max_steps=15, event_sink=renderer.emit)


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
