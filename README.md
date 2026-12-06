# Agent —— 一个可读、可改的终端 AI Agent

一个**手写**的 LLM Agent 实现：两种推理模式（ReAct / Function Calling）+ 一套与业务完全解耦的
Rich 终端界面。没有 LangChain 的 Agent 黑盒，也没有 UI 框架侵入业务代码 —— 每一层都能单独读懂、
单独替换、单独测试。

```text
$ python -m src.cli.react_app
Agent 已启动，输入 q 退出，输入 clear 清空上下文。
╭─ 输入 ──────────────────────────────────────────────────╮
│> 北京天气如何                                            │
╰─────────────────────────────────────────────────────────╯
╭─ 你 ────────────────────────────────────────────────────╮
│ 北京天气如何                                             │
╰─────────────────────────────────────────────────────────╯
💭 需要先查北京经纬度，再查天气
╭─ 工具 · get_latitude_and_longitude ─────────────────────╮
│ 参数  {"name": "Beijing"}                                │
│ 状态  ✔ 成功 · 1180 ms                                   │
│ 结果  {"results": [{"latitude": 39.9042, ...}]}          │
╰─────────────────────────────────────────────────────────╯
╭─ Agent ─────────────────────────────────────────────────╮
│ 北京今天晴，25°C，适合出门。                              │
╰─────────────────────────────────────────────────────────╯
```

---

## 1. 它现在能干什么

| 能力 | 说明 |
|---|---|
| ReAct 推理 | 模型输出 `Thought / Action / Observation`，解析器**边流边解析**，工具结果回喂继续推理 |
| Function Calling | 走 OpenAI 原生 `tools` 协议，由 `src/function_call/` 手写实现（schema 生成、参数校验、错误分类） |
| 流式输出 | 思考与答案都是增量分片，界面按 `stream_id` 归并成一块，边生成边刷新 |
| 工具卡片 | 一次工具调用 = 一张卡：工具名 / 参数 / 成功或失败 / 耗时 / 结果，调用与结果合并刷新同一张卡 |
| 长期记忆 | 每轮问答落盘 `memory/memory.json`，失败不影响本轮 |
| 输入框 | prompt_toolkit 编辑 + 自绘圆角边框，**文本真的在框里**，支持历史、逐字回显、连续输入 |
| 中断处理 | 回答中 `Ctrl-C` = 只取消这一轮；等待输入时 `Ctrl-C` = 退出。都不喷 traceback |
| 多轮上下文 | `clear` 清空上下文；`q/quit/exit` 退出 |

---

## 2. 快速开始

### 2.1 环境

```bash
conda activate Agent          # Python 3.12，已装 rich / prompt_toolkit / openai / pytest
cd <项目根>
pip install -r requirements.txt
```

> 项目用 `pyproject.toml` 里 `[tool.pytest.ini_options] pythonpath = ["src"]` + `tests/conftest.py`
> 双重保证能 import 到 `src`，**不需要** `pip install -e .`。

### 2.2 配置 `.env`

在**项目根目录**创建 `.env`（`src/llm/llm.py` 用 `load_dotenv()` 读它，缺一个就抛 `ValueError`）：

```dotenv
MODEL_ID="MiniMax-M3"
API_KEY="sk-..."
BASE_URL="https://api.minimax.chat/v1"

# 可选：search 工具（src/function_call/tool/tools.py）需要
SERPAPI_API_KEY="..."
```

> ⚠️ 仓库里的 `.env.example` 把 `API_KEY` 写成了 `Model_APT`（早期笔误），照抄是不生效的。

### 2.3 运行

```bash
# ReAct 模式（Thought/Action/Observation）
python -m src.cli.react_app

# Function Calling 模式（原生 tools）
python -m src.cli.fun_call_app
```

在 Windows 上通过 WSL 调用：

```powershell
wsl -d Ubuntu -- bash -lc "cd /home/tmt/code/Python/Agent && source ~/anaconda3/etc/profile.d/conda.sh && conda activate Agent && python -m src.cli.react_app"
```

交互指令：`q` / `quit` / `exit` 退出，`clear` 清空上下文，`Ctrl-C` 中断当前这一轮。

### 2.4 跑测试

```bash
python -m pytest -q                    # 全量
python -m pytest tests/test_ui_ctrlc.py -q     # 单个文件
python -m pytest -q -k "工具卡"          # 按中文用例名筛（用例名就是中文的，很好用）
```

**基线：`195 passed`**。唯一会失败的是 `tests/test_stream_response.py::test_stream_response`
—— 它打真实 LLM，配额耗尽时必然 429，与代码无关。

---

## 3. 架构：三层 + 一个契约

```text
                    ┌──────────────────────────────┐
                    │  src/cli/     组合根          │  ← 唯一同时认识业务层和展示层的地方
                    │  app.py / react_app.py / ...  │
                    └───────────┬──────────────────┘
                     注入 sink │            │ 注入 renderer
              ┌─────────────────▼──┐   ┌───▼─────────────────┐
              │ src/agent/ 业务层   │   │ src/ui/ 展示层       │
              │ base / react /      │   │ renderer / chat /   │
              │ fun_call            │   │ widgets / prompt    │
              └─────────┬───────────┘   └──────────┬──────────┘
                        │                          │
                        └────────┬─────────────────┘
                        ┌────────▼──────────┐
                        │ src/core/events.py│  ← 契约：纯 dataclass，零依赖
                        │ AgentEvent        │
                        └───────────────────┘
```

### 三条铁律（有测试守着，别绕过）

| 规则 | 含义 | 守护测试 |
|---|---|---|
| **`src/core/events.py` 只依赖标准库** | 契约层不能认识 rich / textual / 任何业务包 | `test_ui_events.py::TestCoreLayerPurity` |
| **`src/ui/` 不 import `src/agent/`、`src/llm/`、`src/function_call/`** | 展示层不知道业务长什么样，只认事件 | `test_cli_app.py::TestDependencyInjection` |
| **`src/agent/`、`src/llm/` 不 import `rich` / `textual` / `src.ui`** | 业务层可以脱离终端独立跑（当库用、写脚本、跑评测） | 同上 |

> 这三条不是洁癖。它们换来的是三件具体的事：
> ① 换 UI 库只改一个文件；② agent 能无终端运行（`evals/` 就是这么跑的）；
> ③ 加事件类型不会牵动业务代码。

### 数据流只有一条

```python
# 业务层只管"发生了什么事"
self._notify(EventType.ANSWER, "答案片段", stream_id="answer:1", final=False)

# 展示层决定"怎么画"
def emit(self, event: AgentEvent) -> None: ...

# 组合根把两者接起来（src/cli/react_app.py）
llm = LLM(event_sink=renderer.emit)
agent = ReActAgent(llm, max_steps=15, event_sink=renderer.emit)
```

「发事件」是可选的：`event_sink=None` 时 `_notify()` 静默返回，
所以 `ReActAgent(llm)` 在脚本里照样能用，只是没有界面输出。

---

## 4. 目录结构

### 4.1 源码（`src/`，约 4300 行，不含旧 demo）

| 路径 | 行数 | 职责 | 改动频率 |
|---|---|---|---|
| `src/core/events.py` | 155 | `EventType` 枚举、`AgentEvent` dataclass、`META_*` 键名常量 | 低（加事件类型时才动） |
| **契约层合计** | **185** | | |
| `src/llm/llm.py` | 218 | OpenAI 客户端封装：流式调用、`<think>` 过滤、限流重试 | 低 |
| `src/agent/base.py` | 87 | `Agent` 基类：历史窗口、`_notify()`、长期记忆落盘 | 低 |
| `src/agent/react.py` | 902 | ①`ReActSteamParser` 流式状态机 ②`ReActAgent` 主循环 ③Action 参数宽容解析 | **高** |
| `src/agent/fun_call.py` | 209 | `FunctionCall`：原生 tools 协议驱动 | 中 |
| `src/function_call/tool/models.py` | 185 | `ToolManager` 单例：注册表、schema 导出、执行分发 | 低 |
| `src/function_call/tool/tools.py` | 320 | 三个内置工具：`get_latitude_and_longitude` / `get_weather` / `search` | **高**（加工具就动这里） |
| `src/function_call/argument/models.py` | 389 | `Args` / `Field` / `ParamType`：声明式参数定义 + 校验 + JSON Schema 生成 | 低 |
| `src/function_call/errors.py` | 64 | `ToolError` 家族：`ToolNotFoundError` / `InvalidArgumentsError` / `ToolExecutionError` | 低 |
| `src/memory/` | 226 | `ShortTermMemory`（历史窗口）/ `LongTermMemory`（JSON 落盘） | 低 |
| **业务层合计** | **约 2600** | | |
| `src/ui/renderer.py` | 153 | `Renderer` 抽象（`start/stop/emit/render/pause/resume/abort`）+ `NullRenderer` + `RecordingRenderer` | 低 |
| `src/ui/chat.py` | 263 | `ChatView`：流式块归并、Live 动态区、固化、中断丢弃 | **高**（界面行为问题多半在这） |
| `src/ui/widgets.py` | 248 | 纯函数：事件 → Rich 可渲染对象（面板、卡片、分隔线） | **高**（改样式先看这里） |
| `src/ui/theme.py` | 63 | 样式令牌（颜色/粗斜体），改配色只动这里 | **高**（但只改值） |
| `src/ui/prompt.py` | 294 | 输入框：prompt_toolkit 会话 + 自绘圆角边框 | 中 |
| `src/ui/rich_renderer.py` | 88 | `RichRenderer`：把 `Renderer` 接口实现成 Rich 版 | 低 |
| `src/ui/console.py` | 68 | `get_console()` 单例、`is_interactive()`（非 TTY 降级判断） | 低 |
| `src/ui/__init__.py` | 38 | 惰性导出 `RichRenderer`（`import src.ui` 不连带 import rich） | 低 |
| **展示层合计** | **约 1215** | | |
| `src/cli/app.py` | 203 | `ChatApp`：交互循环、`pause/resume` 协调、Ctrl-C 语义 | 中 |
| `src/cli/react_app.py` | 54 | ReAct 入口 + **依赖注入点**（`build_renderer()` / `build_agent()`） | **高**（换 UI 就改这里） |
| `src/cli/fun_call_app.py` | 47 | Function Calling 入口 | 中 |
| **入口层合计** | **约 320** | | |

### 4.2 其它目录

| 路径 | 说明 |
|---|---|
| `tests/` | 14 个测试文件，195 个用例。**回归网**，改行为时新增用例而不是放宽旧用例 |
| `docs/tui-design.md` | 界面层设计文档（886 行）：为什么这么分层、每轮踩的坑、事件语义约定、DoD |
| `docs/git-commit-message-guide.md` | 提交信息规范 |
| `evals/` | 离线金标准评测：`golden_set.yaml` 7 个 case + `run_golden.py` |
| `scripts/` | 一次性验证脚本：`verify_function_call.py`、`verify_tools_offline.py` |
| `memory/memory.json` | 长期记忆落盘位置（**相对当前工作目录**，所以要在项目根运行） |
| `src/FirstAgentTest/main.py` | 最早的单文件版 demo（275 行），保留作对照，**未接入新架构** |

---

## 5. 一次对话的数据流

以 ReAct 模式问「北京天气如何」为例：

```text
① 用户在输入框敲字 → ChatApp._ask()            src/cli/app.py:149
   读之前 renderer.pause()（收起 Live，否则抢光标），读完 resume()

② ChatApp._handle_turn(question)               src/cli/app.py:173
   try: agent.run(question)
   except KeyboardInterrupt: 只取消这一轮

③ ReActAgent.run()                             src/agent/react.py:393
   循环：
     _run_llm_turn(step)  ──► LLM.think_stream() 逐片 yield
                             └─► ReActSteamParser.feed(片) → 事件
                                  └─► _emit() → _notify(EventType.THOUGHT/ACTION/ANSWER)
                            本轮结束：对每个 kind 再发一次 final=True 的完整文本

     parser.saw_finish → 返回答案
     否则解析 Action → _decode_tool_args() → tool_manager.execute()
        └─► 先发 TOOL_CALL（空 text），执行完再用同一 stream_id 发 TOOL_RESULT(final)
        └─► Observation 回喂历史，进入下一轮
     工具抛错 → 额外发一条 EventType.ERROR（否则用户只看到"卡住"）

④ renderer.emit(event) → ChatView.emit()        src/ui/chat.py:156
   stream_id 已有活动块？ → 追加 / 替换（final 是替换语义）
   否则 → 新建块 → widgets.event_to_renderable() → Live 原地刷新

⑤ 块固化 → console.print() 到滚动区 + _refresh_live()
```

---

## 6. 五个必须懂的概念

### 6.1 `AgentEvent`：唯一的跨层语言

```python
@dataclass(slots=True)
class AgentEvent:
    type: EventType        # USER_INPUT/THOUGHT/ACTION/TOOL_CALL/TOOL_RESULT/ANSWER/ERROR/NOTICE/STATUS
    text: str = ""         # 内容（TOOL_CALL 为空，真实参数在 meta 里）
    meta: dict = {}        # tool_name / arguments / ok / duration_ms / error_kind / step / model
    stream_id: str | None  # 流式归并的钥匙，None 表示一次性事件
    final: bool = False    # 这条流是否已终结
```

### 6.2 `stream_id`：决定"哪些字属于同一块"

| 事件 | `stream_id` |
|---|---|
| 思考 | `thought:{step}` |
| 答案 | `answer:{step}` |
| 工具调用 + 结果 | `tool:{工具名}:{调用序号}`（**同 id**，所以合并成一张卡） |

⚠️ `step` 每轮从 1 重新数，**id 会跨轮复用** —— 这是两个历史 bug 的根源（见 §9.4、§9.5）。

### 6.3 `final=True` 是「替换」不是「追加」

- 流式分片（`final=False`）：`block.text += event.text`
- 终结事件（`final=True`）：`block.text = event.text`，然后固化

所以业务层可以「先发分片给用户看，本轮结束后再发一次完整文本」，界面不会重复。
反过来说：**终结事件的 text 必须是完整内容**，不能只发最后一片。

### 6.4 `Renderer` 接口：展示层的能力清单

```python
start() / stop()          # 生命周期
emit(event) / render(events)   # 收事件（单条 / 批量）
supports_live() -> bool   # 能否原地刷新
set_busy(busy)            # 忙/闲（可显示 spinner）
pause() / resume()        # 让出终端给输入框 ← 不做就会「敲字看不见」
abort()                   # 丢弃未终结的流式块 ← 不做就会「半截粘到下一轮」
```

除 `emit` 外的都有默认实现（空操作），所以接一个新 UI 库只需要实现 `emit`。

### 6.5 `ToolManager` + `Args`：工具是声明式的

```python
class SearchParams(Args):
    query = Field(ParamType.STR, req=True, desc="The search query...")
    num   = Field(ParamType.INT, req=False, desc="How many results. Default 5.")

@tool_manager.register_tool(SearchParams())     # 装饰器 = 注册 + 生成 schema
def search(param: dict[str, Any]) -> dict[str, Any]:
    """Search the web..."""                     # docstring 就是给模型看的工具说明
    return {"results": [...]}
```

`Args` 子类自动得到：`model_json_schema()`（喂给模型）、`validate(values)`（执行前校验，返回校验后的 dict）、
`required_params`（property，必填参数名列表）、`to_json()`（调试用）。
错误会分类抛成 `ToolExecutionError` / `InvalidArgumentsError` / `ToolNotFoundError`，
agent 层据此把**结构化错误**回喂给模型，模型才有机会自我纠正。

---

## 7. 怎么改：六个常见任务

### 7.1 加一个工具（最常见的改动）

**三步**：定义参数类 → 写函数 → 挂装饰器。

```python
# src/function_call/tool/tools.py
from typing import Any

from src.function_call.argument import Args, Field, ParamType   # ⚠️ 从 argument 包导入，不是 .models
from src.function_call.tool.models import tool_manager

class TimeParams(Args):
    timezone = Field(ParamType.STR, req=False, desc="IANA timezone, e.g. Asia/Shanghai.")

@tool_manager.register_tool(TimeParams())
def get_time(param: dict[str, Any]) -> dict[str, Any]:
    """Get the current time in a timezone."""
    ...
    return {"time": "2026-11-28T17:00:00+08:00"}
```

`Args` 是 `Arguments` 的别名（`src/function_call/argument/__init__.py` 里 `from .models import Argument as Arg, Arguments as Args, ParamType, Field`）。
写 `from src.function_call.argument.models import Args` 会 `ImportError` —— `models.py` 里只有 `Arguments`。

要点：
- `docstring` 是**给模型看的**说明，写清楚「什么时候该用」比写实现细节重要；
- 参数描述同样进 schema，数组/枚举要用 `inner_argument=` / `enum=`（参考 `WeatherParams`）；
- 工具函数只做一件事，`return` 可 JSON 序列化的结果，**不要自己 print**；
- 加完跑 `python scripts/verify_tools_offline.py` 看 schema 是否正确导出。

配套测试（放在 `tests/test_search.py` 里最省事，它是离线 monkeypatch 风格）：

```python
from src.function_call.tool import tool_manager

def test_时间工具能注册并执行():
    assert tool_manager.get_tool("get_time") is not None          # 注册成功
    assert tool_manager.execute("get_time", {"timezone": "Asia/Shanghai"})   # 返回 JSON 字符串
```

`ToolManager` 的公开面只有四个：`openai_tools`（喂给模型的 schema 列表）、`get_tool(name)`、
`get_arguments(name)`、`unregister(name)` —— 它**没有** `tool_names` 之类的枚举属性。

### 7.2 换 UI 库（Textual / 自研 TUI）

**只改一个文件**：`src/cli/react_app.py` 的 `build_renderer()`。

```python
def build_renderer() -> Renderer:
    return TextualRenderer()      # 原来是 RichRenderer()
```

然后写 `src/ui/textual_renderer.py`，实现 `Renderer` 的 `emit()`（其余可选）。
`src/agent/`、`src/cli/app.py`、`src/core/` **一行都不用动**。

```bash
conda install textual           # 再把 requirements.txt 里 textual 那一行的注释去掉
```

> 为什么当初没直接上 Textual：本项目的输出是**线性对话流**，Rich 的 `Live` 刚好够用；
> Textual 是全屏 App + Widget 树 + 强制 async，为线性输出付的复杂度不划算。
> 但接口已经留好 —— 真要做多面板 Agent 控制台，加一个 `TextualRenderer` 就行。

### 7.3 加第三种 Agent 模式

```python
# src/agent/my_mode.py
from src.agent.base import Agent
from src.core.events import EventType

class MyAgent(Agent):
    def run(self, question: str) -> str:
        self._notify(EventType.USER_INPUT, question)
        self._history.append({"role": "user", "content": question})

        pieces: list[str] = []
        for piece in self._llm.think_stream(self._context.context):
            pieces.append(piece)
            self._notify(EventType.ANSWER, piece, stream_id="answer:1")   # 分片：追加

        full_text = "".join(pieces).strip()
        self._notify(EventType.ANSWER, full_text, stream_id="answer:1", final=True)  # 终结：替换
        self._history.append({"role": "assistant", "content": full_text})
        return full_text
```

> `_context` 是 `ShortTermMemory`，当前对话历史在 `self._context.context`（一个 messages list），
> 长期记忆窗口在 `self._history`。别写成 `self._context.history` —— 没有这个属性。

再在 `src/cli/` 下加 8 行入口（抄 `react_app.py`）。界面代码零改动。

### 7.4 改配色 / 样式

- **颜色、粗斜体** → `src/ui/theme.py`，改字符串即可（Rich 样式语法：`"bold cyan"`、`"dim italic"`）
- **面板结构、图标**（`╭─ 你 ─╮`、`💭`、`🔧`）→ `src/ui/widgets.py`
- **输入框边框字符、"输入"标题** → `src/ui/prompt.py` 顶部的 `_TL/_TR/_BL/_BR/_H/_V` 与 `BOX_TITLE`

改完跑 `python -m pytest tests/test_ui_rich_renderer.py -q`。

### 7.5 改 ReAct 提示词 / 解析规则

- 提示词：`src/agent/react.py` 的 `REACT_PROMPT_TEMPLATE`（用 `.format()`，**字面花括号要写成 `{{ }}`**）
- 模型写错格式（`name: Beijing` 而不是 JSON）：`_decode_tool_args()`（`src/agent/react.py:535`）
  有四级降级 —— JSON → 去引号裸串 → `key: value` → 裸串映射到首个必填参数。
- 解析状态机：`ReActSteamParser.feed()`（`src/agent/react.py:25`），改之前先跑
  `python -m pytest tests/test_react_parser.py -q`。

### 7.6 加一个新事件类型

1. `src/core/events.py`：`EventType` 加枚举值 → `src/core/__init__.py` 的 `__all__` 不用改（枚举整体导出）
2. `src/ui/widgets.py`：`event_to_renderable()` 加分支
3. `src/ui/chat.py`：如果它是流式的，加进 `_STREAMABLE`
4. `tests/test_ui_events.py` 有「事件类型集合封闭」的断言，需要同步更新

---

## 8. 测试地图

| 测试文件 | 用例数 | 覆盖什么 |
|---|---|---|
| `test_react_parser.py` | 7 | `ReActSteamParser` 状态机：分片切断关键字、Finish 边界、自然语言不误判 |
| `test_react_agent.py` | 9 | ReAct 主循环：失败计数、纯文本兜底、Observation 格式 |
| `test_agent_tool_calling.py` | 21 | Function Calling 全流程 |
| `test_function_call.py` | 15 | `Args`/`Field`/schema/校验/错误分类 |
| `test_memory.py` | 13 | 短期窗口 + 长期落盘 |
| `test_search.py` | 9 | `search` 工具的离线解析（monkeypatch 掉 serpapi） |
| `test_stream_response.py` | 1 | 真实 LLM 流式（**需要配额**，会 429） |
| `test_golden_set.py` | 4 | 金标准集（7 个 case，也可以 `python evals/run_golden.py`） |
| `test_cli_app.py` | 23 | 循环控制、依赖方向断言、事件贯通、端到端渲染 |
| `test_cli_input_and_tool_args.py` | 26 | 输入框行为 + Action 参数宽容解析 + 工具失败可见 |
| `test_ui_events.py` | 12 | 契约层纯度、`with_meta` 不可变、slots 拒未知属性 |
| `test_ui_rich_renderer.py` | 22 | 渲染输出、流式归并、**不重复渲染**回归 |
| `test_ui_third_round.py` | 23 | Finish 标记不外泄、单 `>` 输入框、连续输入 |
| `test_ui_ctrlc.py` | 11 | Ctrl-C 语义、中断后状态干净、入口退出码 |

合计 195（不含 `test_stream_response.py`）。

### 写测试的三条约定

1. **不要修改已有测试文件来"让测试通过"**。它们记录的是已经确定的行为；
   要改行为就新增用例，并在 PR 里说明为什么旧行为不再成立。
2. **先证明测试会红**。写完一个回归测试，把修复临时撤掉跑一次，确认它 FAILED ——
   否则这个测试很可能什么都没测到（本项目已经踩过：一个"两轮提问"的测试
   在 bug 存在时也是绿的，因为两轮都走了同一条分支）。
3. **UI 层用 `StringIO` 当 Console**：
   ```python
   console = Console(file=io.StringIO(), force_terminal=False, color_system=None, width=80)
   ```
   这样输出可断言、无 ANSI 乱码、CI 也能跑。数「面板个数」用 `text.count("╭─")`，
   不要数关键字出现次数（一张卡里工具名可能出现两次）。

---

## 9. 踩过的坑（读代码时会困惑的地方）

这些坑都写在 `docs/tui-design.md` 里，这里只列结论 —— 碰到"为什么要这么写"时先看这里。

### 9.1 Live 动态区和输入框抢同一个光标

Rich 的 `Live` 在终端底部持续重画。prompt_toolkit 画出的输入行落在同一区域，
下一次重画就把它擦掉 → **敲的字看不见，按回车才一次性出现**。

修法：读输入前 `renderer.pause()`（停 Live），读完 `resume()`。
见 `src/cli/app.py:_ask()`。

### 9.2 边框和文字必须由**同一个渲染器**画

第一版是「Rich 画框 + prompt_toolkit 画编辑行」= 两次独立渲染。
prompt_toolkit 管光标，它不知道边框存在，画的那行必然落在框外（用户原话：
「内容还是没有在上面的框里面」）。

修法：用 `PromptSession(show_frame=True)`（边框与输入行同一次渲染），
再覆盖 `_create_layout()` 把内置 `Frame` 换成自绘的 `_RichFrame`（圆角 + Rich 风格标题）。
见 `src/ui/prompt.py`。**不要**在外面再包一层自己的 Frame —— 会嵌套两层边框。

### 9.3 `KeyboardInterrupt` 不是 `Exception`

```text
BaseException
├── KeyboardInterrupt   ← Ctrl-C：except Exception 拦不住！
├── SystemExit
└── Exception
```

`except KeyboardInterrupt` 必须写在 `except Exception` **前面**（或单独一层）。
现在按中断位置分了四种处理，见 `docs/tui-design.md` §十一之五。

### 9.4 中断后必须**丢弃**未终结的流式块

`stream_id` 每轮复用（`answer:{step}`，step 从 1 重新数）。中断时残留的活动块
会让下一轮的分片**续写到旧块**上，屏幕出现「半截新的」。

修法：`ChatView.abort()` 直接 `_active.clear()`（丢弃，不是固化）。

### 9.5 解析器吐的是**增量分片**，而且 `Finish` 产生的是 `answer` 事件

```python
feed("Thought: 让我")  → [("thought", " 让我")]
feed("分片思考")        → [("thought", "分片思考")]     # 增量，不是完整文本
feed("Action: Finish[最终")
             → [("finish", " "), ("answer", "最终")]   # 注意是 answer，不是 action
```

所以：分片一律不带 `final`，**本轮结束**再对每个 kind 发一次完整文本（替换语义）。

### 9.6 模型不一定写 JSON 来传参

实测 MiniMax 会输出 `Action: get_weather[name: Beijing]`。`_decode_tool_args` 因此有四级降级，
并且提示词里写明了正反例。改动这里务必跑 `TestDecodeToolArgs` 和 `TestEndToEndWrongSyntax`。

### 9.7 长期记忆按**当前工作目录**落盘

`LongTermMemory` 默认路径是 `./memory/memory.json`。在别的目录启动，
就会在别处新建一份记忆文件 —— 所以要么在项目根运行，要么显式传 `dir_name`。

---

## 10. 已知限制

| 限制 | 说明 |
|---|---|
| 单进程 REPL | 没有并发会话、没有多用户；`ToolManager` 是全局单例 |
| Textual 未实现 | `Renderer` 接口和入口注入点已就绪，但 `TextualRenderer` 没写 |
| 无 token 计数 | 历史窗口按「轮数」截断（`history_turns=10`），不是按 token |
| 长期记忆是整份重写 | 每轮 `json.dump` 全量覆盖，数据量大时该换增量写 |
| `src/FirstAgentTest/main.py` | 最早的单文件 demo，未重构、未接入新架构（按约定保留） |
| 评测集规模小 | `evals/golden_set.yaml` 只有 7 个 case，够做冒烟不够做回归 |

---

## 11. 推荐阅读顺序

想快速看懂这套代码，按这个顺序读（**总共约 700 行**）：

1. `src/core/events.py`（155 行）—— 先认识唯一的跨层语言
2. `src/cli/react_app.py`（54 行）—— 看依赖注入怎么把两头接起来
3. `src/cli/app.py`（203 行）—— 交互循环、`pause/resume`、Ctrl-C
4. `src/agent/react.py` 的 `run()` + `_run_llm_turn()` + `_emit()` —— 业务主循环
5. `src/ui/rich_renderer.py`（88 行）→ `src/ui/chat.py`（263 行）—— 事件怎么变成画面
6. `src/ui/widgets.py`（248 行）—— 最后再看，这里只有"长什么样"，没有逻辑

## 12. 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/development-guide.md`](docs/development-guide.md) | **开发流程与编码规范**：从接到需求到提交的六个阶段、三条分层铁律、测试规范、提交前自检清单 |
| [`docs/tui-design.md`](docs/tui-design.md) | 界面层完整设计：选型对比、分层理由、事件语义、五轮修复的根因与验证、DoD |
| [`evals/README.md`](evals/README.md) | 金标准集怎么用、怎么加 case |
| [`docs/git-commit-message-guide.md`](docs/git-commit-message-guide.md) | 提交信息规范 |

---

**一句话总结架构**：业务层只会"发事件"，展示层只会"画事件"，
`src/core/events.py` 是它们之间唯一的约会地点，`src/cli/` 是唯一知道双方名字的媒人。
