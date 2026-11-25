# ReAct Agent × function_call 模块对齐 —— 设计文档

日期：2026-11-25　状态：**已通过评审**（v3，2026-11-25 用户确认；v2 已按 `docs/function_call_architecture.md` 的实测结论修订）
涉及文件：`src/agent/agent.py`、`src/function_call/tool/models.py`、`src/function_call/tool/tools.py`、`src/function_call/tool/__init__.py`、`tests/*`

---

## 0. 一句话结论

**提示词不是"写得不够好"，而是和解析器说的不是一门语言。**
现在的 `REACT_PROMPT_TEMPLATE` 让模型输出散文式的 `Action: 我需要先调用工具 xxx`，
而解析器只认 `Action: 工具名[参数]`；提示词里**没有 `Finish[...]`**，
而代码唯一的成功出口就是 `parser.saw_finish`。两者一对不上，模型每一轮都在写代码读不懂的东西。

同时代码侧还有一处**一级阻塞**：`src/function_call/tool/models.py` 里没有模块级
`tool_manager` 实例 → `from src.function_call.tool import tool_manager` 直接 ImportError
→ `src.agent` 整包导入失败 → **4 个测试文件全部 collection error**（已实测）。

---

## 1. 现状实测（2026-11-25，conda env `Agent`，Python 3.12.16）

```
$ python -m pytest -q
ImportError: cannot import name 'tool_manager' from 'src.function_call.tool.models'
ERROR tests/test_function_call.py
ERROR tests/test_react_agent.py
ERROR tests/test_react_parser.py
ERROR tests/test_search.py
!!!! Interrupted: 4 errors during collection !!!!
```

### 1.1 提示词 ↔ 代码的 5 个硬缺口

| # | 缺口 | 位置 |
| --- | --- | --- |
| 1 | 提示词没有 `Finish[...]`，Agent 唯一成功出口是 `parser.saw_finish` → 模型永远不收尾 | `agent.py:581` vs 模板 726-741 |
| 2 | 提示词让模型写 `Action: 我需要先调用工具 function_name,...`；解析器只认 `^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(.*)\]\s*$` → 每次调用都解析失败 | 模板 735 vs `agent.py:643-652` |
| 3 | 提示词里没有任何工具清单/参数说明，模型不知道 `function_name` 有哪些、参数怎么传 | 模板只有 `{history}` 一个占位符 |
| 4 | 提示词里的「无法调用工具」分支，代码里没有对应实现 → 被当成 action 行 → 解析失败 → 连续失败退出 | 模板 736 |
| 5 | 提示词没说明 Observation 协议（下一轮会收到 `Observation: ...`，`ERROR` 表示上一步错了） | 回写点 `agent.py:635` |

### 1.2 代码侧必修（按优先级）

| P | 问题 | 位置 |
| --- | --- | --- |
| **P0** | `models.py` 缺模块级 `tool_manager = ToolManager()` → 整包 ImportError | `tool/models.py` 末尾 |
| **P0** | `tools.py` 顶层 `print(tool_manager.to_json())` → import 即刷屏 | `tools.py:144` |
| **P0** | `agent.py:620` `tool_manager.get_tool(tool_name)` 拿到的是**函数对象**，随后 `tool_function(tool_input)` 传**字符串**；新工具签名是 `func(param: dict)` → 必然炸。正确入口是 `tool_manager.execute(name, arguments_dict)` | `agent.py:620-628` |
| **P0** | `agent.py:689` `self._llm_client.think_stream(self.context.context)`：真实客户端的 `think_stream(response)` 期望的是 **response 对象**，不是消息列表 → `chunk.choices` AttributeError。而测试里的 `FakeLLM.think_stream(chat_history)` 恰好是消息列表签名 —— **所以测试是绿的，真实链路是坏的** | `agent.py:89` vs `agent.py:689` |
| **P1** | `agent.py:37` 默认 `stream=False`；`agent.py:186-200` `_think_filter` 返回 `match.group(1)`（**think 里的思考内容**），无 think 标签时返回 `""` → 非流式路径拿不到答案 | `agent.py:193` |
| **P1** | `ReActAgent.__init__` 没有 tool_manager 形参，`__main__` 却按 `ReActAgent(llm_client, tool_manager, 15)` 调用 → `max_steps` 变成 tool_manager 对象 → `range()` TypeError | `agent.py:492` vs `agent.py:749` |
| **P1** | `LongTermMemory(..., "../../memory")` → 存到 `<dir>` 外面；测试期望 `<dir>/memory/memory.json` | `agent.py:506` |
| **P1** | 工具注册表为空：`tool/__init__.py` 只导出 `.models`，`tools.py` 从不被 import → `get_weather` 等工具没注册 | `tool/__init__.py:1` |
| **P2** | `search()` 还在 agent.py 里当裸函数，且没注册进 ToolManager | `agent.py:204-285` |

### 1.3 已核实**不需要**改的部分（你的架构文档担心过）

| 项 | 现状 |
| --- | --- |
| `execute()` 的单 dict 约定 | ✅ 已是 `func(validated)`（`tool/models.py:88`） |
| `strict` 硬编码 | ✅ 已是 `False`（`tool/models.py:57`），有可选参数时 API 不会拒收 |
| `Arguments.__init_subclass__` | ✅ 已实现：沿 MRO 反向合并 + `copy.copy` 每实例隔离（`argument/models.py:243-256`） |
| `required_params` | ✅ 已存在（`argument/models.py:279`）—— 裸字符串载荷映射要用它 |
| 重依赖是否装齐 | ✅ `openmeteo_requests` / `requests-cache` / `retry-requests` / `serpapi` / `tiktoken` 全在 |

---

## 2. 目标 / 非目标

### 目标
- Agent 真正用上 function_call 模块：工具自动注册、参数 schema 校验、执行统一收口。
- **提示词与解析器、与代码实际执行的协议逐字对齐**，模型输出的每一行都能被解析。
- 保留「手写 ReAct 协议解析」这个学习目标（text 模式为主线）。
- 文本 ReAct 与原生 Function Calling 共用同一条工具执行管线。

### 非目标（YAGNI）
- 不做工具并行执行（多工具按顺序执行）。
- 不做工具调用的自动重试/降级（由模型读 ERROR 自行改正）。
- 不引入 LangChain / Pydantic 消息对象（保持 OpenAI 风格 dict）。
- 不重构 `src/memory/` 架构（只修 dir_name）。
- 不做 native 模式的流式增量打印（`tool_calls` 增量拼装需要额外一层）。

---

## 3. 关键决策

| 决策 | 选择 | 理由 |
| --- | --- | --- |
| 技术路线 | **A 为主线（文本 ReAct）+ B 作为开关（原生 function calling）** | 保住手写 ReAct 的学习价值，同时让新模块的 schema 校验、原生 tools 真正被用上；两种模式共用一条执行管线，代码不膨胀成两套 |
| 服务端能力 | 目标服务**支持 `tools` 参数** | native 模式可以真做，不是空壳 |
| `search()` | **注册成正式工具**，函数体从 agent.py 搬到 `tool/tools.py` | agent.py 只做编排；工具清单统一由 ToolManager 管 |
| 一轮几个工具 | **允许一轮多个** | 互不依赖的查询可以一次问完；有依赖的（geo→weather）靠 Observation 分轮解决 |
| 多工具线格式 | **多行 `Action:`**（每行一个调用） | 与既有 Thought/Action/Finish 线格式一致，模型输出稳定；解析器改动小 |
| `Finish` 判定 | **采用你实测过的规则**（剥离空白后以 `Finish` 开头；是前缀则等下一 chunk） | 见 §6.2，比"必须紧跟 `[`"更稳 |
| 载荷解码 | **采用你的规则**：以 `{` 开头按 JSON 解，否则裸字符串映射到第一个必填参数 | 见 §6.3，单参/多参工具都能用，模型可自由选格式 |
| 提示词教哪种格式 | **只教 JSON**；裸字符串只作为代码层兼容兜底，不写进提示词 | 统一一种格式，输出更稳定、省 token、少出错 |
| native 模式打印 | **要流式**（与 text 模式观感一致） | 需要额外实现 `tool_calls` 增量拼装，见 §8.1 |
| 测试 | **一起改成新写法** | 回归网不能断；旧签名已与新模块不兼容 |

---

## 4. 统一抽象 ToolCall

两种模式唯一的差别是「**从模型的哪一段输出里拿到工具调用**」：

```
  text 模式 ─────────►  ToolCall{name, arguments: dict}  ─────────►  ToolBridge
  (解析 Action 行)                                          └──► tool_manager.execute(name, arguments)
  native 模式 ───────►                                          └──► "Observation: ..." 文本
  (message.tool_calls)
```

- **text 模式**：`ReActSteamParser` 切出 `Action:` 行 → 载荷解码 → `ToolCall`
- **native 模式**：`message.tool_calls` → `json.loads(tc.function.arguments)` → `ToolCall`
- **`ToolBridge`**：新增的单一收口（解码、校验、异常捕获、Observation 文案），两边共用
  → 从根上消灭「三套工具调用约定互相不一致」的历史坑。

---

## 5. 数据流

### 5.1 text 模式（默认）
```
user 问题
  → client.think_stream(context)  ──►  parser.feed(delta)
       ├─ "Thought: ..."      → parser.thought
       ├─ "Action: name[...]" → parser.actions（可多行）
       └─ "Finish[答案]"      → saw_finish，结束
  → ToolBridge.execute_calls(calls)
       → 每条调用产生一条 "Observation: ..." (role=user) 追加进上下文
  → 回到模型，进入下一轮
```

### 5.2 native 模式
```
user 问题
  → client.chat(context, tools=tool_manager.openai_tools)
       ├─ message.tool_calls 非空
       │    → ToolBridge 执行
       │    → 上下文追加 assistant{content:"", tool_calls:[...]} + tool{tool_call_id, content}
       │    → 下一轮
       └─ message.tool_calls 为空 → message.content 即最终答案 → 结束
```

---

## 6. 协议细节（三处最容易写错的地方）

### 6.1 占位符机制：不用 `str.format`
Action 示例必然含 JSON 花括号：
```
Action: get_latitude_and_longitude[{"name": "北京"}]
```
`str.format` 会把 `{"name": "北京"}` 当占位符 → KeyError。
→ 模板用 **`string.Template.safe_substitute`**，占位符写作 `$tools` / `$history`，
模板里可以随意出现 JSON 花括号，且没有任何转义负担。

### 6.2 `Finish` 判定（采用你实测过的规则）
**问题不在"括号内"，而在"buffer 内"**：chunk 边界可能把 `Finish` 推到 buffer 开头。

正确判据：**剥离前导空白后，buffer 以 `Finish` 开头**才算真 Finish；
若 stripped 是 `Finish` 的前缀（`Fin` / `F`），说明数据还不够，等下一个 chunk。

```python
if self._state == "action":
    nl = self._buf.find("\n")
    stripped = self._buf.lstrip()

    if stripped.startswith(self._FINISH):          # 真 Finish
        if nl < 0 and len(stripped) < len(self._FINISH):
            break                                  # 数据不够
        self._record(out, "finish", self._buf[:len(self._buf) - len(stripped)])
        self._buf = stripped[len(self._FINISH):]
        self._state = "answer"
        continue

    if nl < 0 and self._FINISH.startswith(stripped):
        break                                      # 还可能是前缀 → 等更多数据

    if nl >= 0:                                    # 确定是工具调用，等换行
        self._record(out, "action", self._buf[:nl])
        self._buf = self._buf[nl:]
        self._state = "after_action"                # ← 改动点：不再是 done
        continue
    break
```

**为什么换行是可靠边界**：JSON 字符串字面量不允许裸换行，所以"等到换行再发 action 事件"
不会截断合法 JSON。解析器因此不需要理解 JSON，也不需要括号计数。

### 6.3 载荷解码（采用你的规则）
- 载荷以 `{` 开头 → 按 JSON 解（`json.JSONDecoder().raw_decode`），必须是对象
- 否则 → 裸字符串，映射到该工具的**第一个必填参数**（用 `Arguments.required_params[0]`）

> **提示词只教 JSON 格式**（§7.1），裸字符串只是代码层的兼容兜底，不出现在提示词里——
> 模型只需产出一 种格式，解析器多留一条分支纯属防御性编程。

需要一个新接口拿到某工具的 Arguments 实例：
```python
# ToolManager 新增
def get_arguments(self, name: str) -> Arguments | None:
    return self._argument_index.get(name)
```
（`_argument_index` 已经在 `models.py:26` 存在，只是没有公开出口。）

### 6.4 多 Action：解析器新增 `after_action` 状态
```
seek → thought → action → after_action → answer → done
                   ↑_______|  (记录完一行 Action 后回到这里扫描下一个)
```
`after_action` 规则：
- 剥掉前导空白后，以 `Action:` 开头 → 记录一条 action，继续留在 `after_action`
- 以 `Thought:` 开头 → 回到 `thought`
- 以 `Finish` 开头 → 进 `answer`
- 都不是 → 这段是夹在两个 Action 之间的散文 → 记为 `thought`，继续扫描
- 关键字必须**在行首**（前面只能是空白/换行），否则不算

`actions: list[str]` 是新增的累积属性；`action` 改为 property 返回 `actions[0]`
（兼容 `tests/test_react_parser.py` 现有 4 处断言）。

---

## 7. 提示词契约

### 7.1 text 模式模板（全文）
```
你是一个有能力调用外部工具的智能助手。
请根据用户的问题，合理使用下面的工具来获取信息并给出最终答案。
请使用中文回答，不要使用 Markdown 格式，我这是终端不能渲染。

【可用工具】
$tools

请严格按照以下格式进行回应，每次回复只包含下面这两行：

Thought: 你的思考过程：现在还缺什么信息、下一步该做什么。
Action: 你决定采取的行动，必须是下面三种之一：
- 调用工具：Action: 工具名[{JSON参数}]
  一行只能调用一个工具；可以连续写多行 Action，表示多个互不依赖的调用。
  参数必须符合该工具的参数说明，字符串用双引号。
  例：Action: get_latitude_and_longitude[{"name": "Beijing"}]
  例：Action: search[{"query": "北京今天天气"}]
- 给出最终答案：Action: Finish[最终答案]
  答案用自然语言，不要在里面写 JSON。
- 现有工具确实无法满足需求：
  Action: Finish[Sorry! 我无法通过现有的外部工具执行 <具体需求>, 请为我安装或提供新的工具以满足需要, 函数的名称可以是 <new_function_name>]

【多工具的规则】
- 多行 Action 表示多个互不依赖的调用，我会按顺序执行，并把结果依次发给你。
- 如果后一个工具的入参依赖前一个的结果（先地理编码拿经纬度、再用经纬度查天气），
  只能先写第一个，等 Observation 回来再写第二个。

【工具返回】每轮结束，我会把工具结果作为 Observation: <结果> 发给你。
- Observation: ERROR ... 表示上一步的工具名或参数有问题，读懂错误后用正确的写法重试。
- 收到 Observation 后继续推理，直到用 Finish[...] 收尾。

【历史对话】
$history
```

### 7.2 工具清单渲染
新增 `render_tools_for_prompt(tools: ToolManager) -> str`，从 `tools.openai_tools` 渲染成：
```
- get_latitude_and_longitude: Get the current geographic coordinates (latitude and longitude).
  参数: name(string, 必填) The name of the location. It must be English or Pinyin.
        count(integer, 选填) The number of search results to return.
```
规则：必填标 `必填`、选填标 `选填`、附参数描述；**输出里不出现 `{` `}`**（避免和 JSON 示例混淆）。

### 7.3 native 模式模板（全文）
```
你是一个有能力调用外部工具的智能助手。
请根据用户的问题，合理使用下面的工具来获取信息并给出最终答案。
请使用中文回答，不要使用 Markdown 格式，我这是终端不能渲染。

【可用工具】
$tools

需要信息时直接调用工具；拿到工具结果后给出最终答案，不要复述工具的原始输出。
```
native 模式下完整 schema 由 API 的 `tools` 参数携带，提示词里只留简短列表。

---

## 8. 组件设计

### 8.1 传输层 `MyLLMClient`（不认识 ReAct 协议）
```python
def think_stream(self, chat_history, temperature: int = 0) -> Iterator[str]:
    """发请求 + 过滤 <think> + yield 干净文本增量（text 模式用）"""

def think(self, chat_history, temperature: int = 0) -> str:
    """非流式，返回最终文本（修正 _think_filter）"""

def chat(self, chat_history, tools=None) -> ChatCompletionMessage:
    """非流式 + 带 tools 参数，返回整条 message（native 模式备用路径）"""

def chat_stream(self, chat_history, tools=None) -> Iterator[ChatCompletionChunk]:
    """流式 + 带 tools 参数，yield 原始 chunk（native 模式用）"""
```
- **`think_stream` 的签名从 `(response)` 改成 `(chat_history)`**：它自己发请求。
  这样 `FakeLLM.think_stream(chat_history)` 的约定和真实客户端一致，测试才不是"假绿"。
- `_think_filter` 修正：返回**去掉 think 标签后的正文**，而不是 `match.group(1)`。
- `_stream_with_think_filter` 保持现状（跨 chunk 标签断裂、尾部保留 7/8 字符）。
- 重试逻辑抽成 `_with_retry(fn)`，四个方法共用：
  `APIConnectionError` / `APITimeoutError` / `RateLimitError` 退避重试，其余异常直接放弃。

#### 8.1.1 native 模式的流式与 `tool_calls` 增量拼装

native 模式也要流式打印，所以传输层必须把 `tool_calls` 的增量分片拼回完整调用。
OpenAI 兼容接口的流式分片里，`delta.tool_calls` 是一个**列表**，每项带 `index`：

- `index` → 第几个工具调用（一次并行调用会有多项）
- `delta.id` → 只在第一个分片出现
- `delta.function.name` → 工具名，可能被拆成多个分片
- `delta.function.arguments` → **JSON 文本片段**，必须按序拼接后再 `json.loads`

累积逻辑（放在 `ReActAgent` 的 native 分支，或独立成 `ToolCallAccumulator`）：

```python
slots: dict[int, dict] = {}          # index → {"id": str, "name": str, "arguments": str}
for chunk in client.chat_stream(ctx, tools=tool_manager.openai_tools):
    delta = chunk.choices[0].delta
    if getattr(delta, "content", None):
        yield delta.content            # 文本增量 → 立即打印
    for tc in getattr(delta, "tool_calls", None) or []:
        slot = slots.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
        if getattr(tc, "id", None):
            slot["id"] = tc.id
        fn = getattr(tc, "function", None)
        if fn is not None:
            slot["name"] += fn.name or ""
            slot["arguments"] += fn.arguments or ""
# 分片拼完后再 json.loads(slot["arguments"])
```

两个坑：
1. `fn.arguments` 可能是**半个 JSON**（如 `{"na` + `me":"北"}`）→ 只能在拼完之后解一次
2. `slot["arguments"]` 为空字符串时（有些服务会这样）→ 视作 `{}`

### 8.2 协议层 `ReActSteamParser`（仅 text 模式使用）
见 §6.2 / §6.4。改动：
- action 状态：采用"剥离空白后以 Finish 开头"的判据；记录 action 后进 `after_action`（不再进 done）
- 新增 `after_action` 状态
- 新增 `actions: list[str]`；`action` 改为 property（返回 `actions[0]`）
- `thought` / `answer` / `saw_finish` 语义不变

### 8.3 工具桥 `ToolBridge`（新增）
```python
@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]

class ToolBridge:
    def __init__(self, tools: ToolManager): ...
    def parse_action_line(self, text: str) -> ToolCall | None: ...   # "name[载荷]" → ToolCall
    def execute(self, call: ToolCall) -> str: ...                   # 返回 observation 文本
    def execute_calls(self, calls: list[ToolCall]) -> list[str]: ...
```
`parse_action_line`：整串匹配 `^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(.*)\]\s*$` → 载荷按 §6.3 解码。

`execute` 的错误文案（全部以 `ERROR ` 开头，外层再包 `Observation: `）：

| 场景 | 文案 |
| --- | --- |
| 工具名不存在 | `ERROR 未找到名为 'x' 的工具。可用工具: a, b, c` |
| 参数不是合法 JSON | `ERROR Action 参数不是合法 JSON: <片段>` |
| 参数不是 JSON 对象 | `ERROR Action 参数必须是 JSON 对象` |
| schema 校验失败 | `ERROR 参数不合法: <msg>` |
| 工具内部抛异常 | `ERROR 工具执行失败: <ExcType>: <msg>` |

### 8.4 业务层 `ReActAgent`
```python
def __init__(self, client, tool_manager=None, mode="text", max_steps=15,
             max_retry_count=3, long_memory_dir="./", history_turns=10): ...
```
- `tool_manager=None` → 用全局单例（显式依赖，便于测试注入）
- `mode`：`"text"` | `"native"`
- `run(question)` 分叉：

```
text 模式:
    llm_output, parser = self._run_llm_turn()
    if parser.saw_finish:  → 返回 parser.answer
    calls = [c for c in (bridge.parse_action_line(a) for a in parser.actions) if c]
    if 没有 action 行:
        → 直接作答兜底（现有 _extract_plain_answer 逻辑保留）
    observations = bridge.execute_calls(calls)
    → 逐条追加 "Observation: {obs}" (role=user)

native 模式:
    slots, text_parts = {}, []                    # §8.1.1 的增量拼装
    for chunk in client.chat_stream(context, tools=tool_manager.openai_tools):
        → 文本增量即时打印并进 text_parts；tool_calls 分片累积进 slots
    if slots 非空:
        calls = [ToolCall(slot["name"], json.loads(slot["arguments"] or "{}")) for slot in slots.values()]
        observations = bridge.execute_calls(calls)
        → 追加 assistant{content:"", tool_calls:[...]} + 每个 tool{tool_call_id, content}
    else:
        → 返回 "".join(text_parts)（最终答案）
```
native 模式的两个坑（必须遵守）：
1. `tool_calls` 消息进上下文时 `content` 用 **`""`，不能是 `None`**
   —— `Memory._calculate_single_message_tokens` 里 `self._encoder.encode(None)` 会抛异常
2. `ChatCompletionMessage` 是对象，记忆层只认 dict → 必须转成 dict 再进上下文

### 8.5 工具注册接线
- `tool/models.py` 末尾补 `tool_manager = ToolManager()`（P0，当前整包 ImportError 的根因）
- `tool/__init__.py`：
  ```python
  from .models import ToolManager, tool_manager
  from . import tools  # noqa: F401  # 触发注册
  ```
  → 谁 import 工具包，注册表就是全的；不再出现"注册表是空的"
- `tool/tools.py`：
  - 删掉底部 `print(tool_manager.to_json())`
  - 新增 `SearchParams(Args)` + `search(param: dict)`（函数体从 agent.py 搬过来）
  - `serpapi` import 一并搬过来
- `agent.py`：删掉本地 `search()` 与 `_serpapi_client()`，改从 `tool.tools` 导入

### 8.6 `ToolManager` 单例与测试隔离
`ToolManager.__new__` 缓存 `_instance` → 所有测试共享注册表。两个选项：
- (a) 加 `unregister(name)`，测试用完清掉自己的假工具
- (b) 测试工具用**全局唯一名字**（如 `__test_search__`）
→ 倾向前者，更干净。

---

## 9. 错误处理 / 记忆 / 上限

- **失败计数**：连续失败数；成功执行一次工具即清零（保持现有语义）
- **两个独立闸门**：`max_steps`（总步数）与 `max_retry_count`（连续失败数）
- **到上限时**：返回目前能拿到的最好答案，拿不到返回 `""`，并打印明确原因
- **LLM 调用失败**：也要往上下文写一条 `Observation: ERROR ...`，
  否则模型看不到失败原因，循环只是拿同一份上下文空转
- **长期记忆**：只存 `(question, final_answer)`；dir_name 从 `"../../memory"` 改为 `"memory"`
- **Observation 的 role**：`role="user"` + `Observation: ` 前缀（沿用现有测试断言）

---

## 10. 测试计划（实测确认的改动面）

| 文件 | 改动 |
| --- | --- |
| `tests/test_function_call.py` | **要改一处**：第 220 行 `def search(q)` → `def search(param: dict)`（因为 `execute()` 已是单 dict 约定，你现在调用 `search({"q": "天气"})` 会 TypeError）。其余 14 例不动 |
| `tests/test_react_agent.py` | `make_agent` 改新注册写法（`Args/Field` + 装饰器 + 单 dict 函数）；`FakeLLM.think_stream(chat_history)` 约定保持（客户端签名改了以后两边才一致）。新增：① 一轮两个工具 → 两条 Observation ② 参数非法 → `Observation: ERROR ...` ③ 「无法调用工具」的 Finish → 直接返回该答案 ④ native 模式 tool_calls → 执行 → 下一轮返回最终答案 ⑤ native 模式 assistant 消息 content 为 `""` 而非 `None` ⑥ **native 流式：tool_calls 分片（工具名拆两片、arguments 拆两片）能拼回完整调用** |
| `tests/test_react_parser.py` | 现有 7 例**必须保持绿**；新增：① 一轮两个 Action 都被收集 ② `Action: Finished my work` 不误判为 finish ③ `Action: search[{"query":"Finish plan"}]` 跨 chunk 不误判（回归你 §4.6 的实测） |
| `tests/test_search.py` | monkeypatch 目标从 `src.agent` 改到 `src.function_call.tool.tools`（函数搬家导致） |
| `tests/test_memory.py` | 不动 |

全部离线：`FakeLLM` 按脚本返回 chunk / message，工具用假实现，`tmp_path` 隔离长期记忆。

---

## 11. 实施顺序

| 步 | 动作 | 涉及文件 | 该步之后 |
| --- | --- | --- | --- |
| 1 | 补 `tool_manager = ToolManager()`；删 `tools.py` 底部 print；`tool/__init__.py` 触发注册 | `tool/models.py`、`tool/tools.py`、`tool/__init__.py` | **4 个 collection error 消失**，能看到真实失败数 |
| 2 | 修 `execute()` 契约相关的一处测试（`def search(param: dict)`） | `tests/test_function_call.py` | function_call 全绿 |
| 3 | 传输层：`think_stream(chat_history)` 自发请求；修 `_think_filter`；抽 `_with_retry`；加 `chat(chat_history, tools)` + `chat_stream(chat_history, tools)` | `agent.py:32-200` | 真实链路可跑 |
| 4 | 协议层：采用"以 Finish 开头"判据；新增 `after_action` 状态；`actions` 列表 | `agent.py:290-482` | parser 测试全绿 + 新增用例 |
| 5 | 工具桥：`ToolCall` + `ToolBridge`；`ToolManager.get_arguments` | 新文件 / `tool/models.py` | — |
| 6 | 业务层：`ReActAgent` 加 `tool_manager`/`mode` 形参；`run()` 分叉；`__init__`/`__main__` 同步；dir_name 修成 `memory` | `agent.py:483-699` | agent 测试全绿 |
| 7 | 提示词：两份模板 + `render_tools_for_prompt` + `string.Template` 注入 | `agent.py` | — |
| 8 | `search()` 搬家 + `tests/test_search.py` 改 monkeypatch 目标 | `tool/tools.py`、`agent.py`、`tests/test_search.py` | 全量绿 |

第 1 步做完就能看到真实基线（现在被 ImportError 挡着，什么都跑不了）。

---

## 12. 待定项（**已全部确认**）

| 项 | 结论 |
| --- | --- |
| 裸字符串载荷要不要教给模型 | **不教**。提示词只教 JSON；裸字符串留在代码里做兜底（§6.3） |
| native 模式要不要流式打印 | **要**。传输层加 `chat_stream` + `tool_calls` 增量拼装（§8.1.1） |
| `ToolManager.unregister()` | **加**。单例注册表跨测试共享，需要能卸掉测试自己的假工具（§8.6） |
| 一轮多个工具的执行顺序 | **顺序执行**（不并行），Observation 按顺序追加 |

---

## 13. 验收标准

- `python -m pytest` 全绿；现有回归用例 docstring 描述的 bug 没有复发
- 用假 LLM + 假工具跑通 text 模式全链路：单工具、多工具、参数非法重试、Finish 收尾、
  「无法调用工具」收尾
- native 模式全链路跑通：tool_calls → 执行 → tool 消息回填 → 最终答案
- `python -m src.agent.agent` 能起来并接受输入（需要真实 API key，不纳入自动化测试）
- **提示词里出现的每一种行格式，解析器都能解析**（提示词与解析器逐字对齐）
