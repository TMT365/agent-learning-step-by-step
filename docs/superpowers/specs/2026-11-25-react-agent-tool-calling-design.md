# ReAct Agent × function_call 模块对齐 —— 设计文档

日期：2026-11-25
状态：待用户评审
涉及文件：`src/agent/agent.py`、`src/function_call/tool/models.py`、`src/function_call/tool/tools.py`、`tests/*`

---

## 1. 背景与问题

function_call 模块（`src/function_call/`）已经搭好：`Args/Field` 声明参数 → `model_json_schema()`
出 JSON Schema → `@tool_manager.register_tool(...)` 注册 → `tool_manager.execute(name, arguments)`
先 `validate()` 再调用。`tools.py` 里已有 `get_latitude_and_longitude` / `get_weather`。

但 `src/agent/agent.py` 仍是旧的「文本 ReAct + 裸函数调用」写法，与新模块对不上，
**当前状态跑不通**。同时用户重写的 `REACT_PROMPT_TEMPLATE` 与代码实际执行的协议脱节。

### 1.1 提示词 ↔ 代码的 5 个硬缺口

| # | 缺口 | 位置 |
| --- | --- | --- |
| 1 | 提示词没有 `Finish[...]`，而 Agent 唯一的成功出口是 `parser.saw_finish` → 模型永远不收尾 | `agent.py:581` |
| 2 | 提示词让模型输出 `Action: 我需要先调用工具 function_name,...`；解析器只认 `name[input]` 正则 → 每次调用都解析失败 | 提示词 vs `agent.py:643-652` |
| 3 | 提示词里没有任何工具清单/参数说明，模型无从知道 `function_name` 是什么 | 旧模板的 `{tools}` 占位符被删 |
| 4 | 提示词里的「无法调用工具」分支在代码里没有任何实现 → 被当成 action 行 → 解析失败 → 连续失败退出 | 提示词 vs 无对应代码 |
| 5 | 提示词没说明 Observation 协议（下一轮会收到 `Observation: ...`，`ERROR` 表示上一步错了） | 回写点 `agent.py:635` |

### 1.2 即使提示词修好，代码侧仍然跑不起来的 5 处

1. **工具注册表是空的**：`src/function_call/tool/__init__.py:1` 只导出 `.models`，
   `tools.py` 从未被 import → 装饰器不执行 → `get_weather` 等工具未注册；
   `agent.py` 里的 `search()` 也没注册。模型调什么都是「未找到名为 xxx 的工具」。
2. **工具调用方式错**：`agent.py:628` `tool_function(tool_input)` 传字符串，
   而新工具签名是 `get_weather(param: dict)` → `param.get()` 对 str 抛 AttributeError。
   正确入口是 `tool_manager.execute(name, arguments: dict)`（`models.py:75`，内部
   `validate()` 后 `func(validated)`，正好对上单 dict 形参）。
3. **传输层接错线**：`agent.py:689` `self._llm_client.think_stream(self.context.context)`
   把**消息列表**当成 API response 传进去，`_stream_with_think_filter` 第一行 `chunk.choices`
   就 AttributeError。
4. **非流式路径是坏的**：`agent.py:37` 默认 `stream=False`；`agent.py:193` `_think_filter`
   返回 `match.group(1)`（`<think>` 里的**思考内容**），没有 think 标签时返回 `""` → 答案丢失。
5. **构造函数签名与调用不一致**：`agent.py:492` 没有 tool_manager 形参，`agent.py:749` 却按
   `ReActAgent(llm_client, tool_manager, 15)` 调用 → `max_steps` 变成 tool_manager 对象 →
   `range()` TypeError。顺带 `LongTermMemory(..., "../../memory")` 的 dir_name 拼错，
   测试期望 `<dir>/memory/memory.json`。

---

## 2. 目标 / 非目标

### 目标

- 让 Agent 真正用上已完成的 function_call 模块：工具自动注册、参数有 schema 校验、执行统一收口。
- 提示词与解析器、与代码实际执行的协议**逐字对齐**，模型输出的每一行都能被解析。
- 保留「手写 ReAct 协议解析」这个学习目标（text 模式为主线）。
- 文本 ReAct 与原生 Function Calling 共用同一条工具执行管线。

### 非目标（YAGNI）

- 不做工具并行执行（多工具按顺序执行）。
- 不做工具调用的自动重试/降级（由模型读 ERROR 自行改正）。
- 不引入 LangChain / Pydantic 消息对象（保持 OpenAI 风格 dict）。
- 不重构 `src/memory/` 的架构（只修 `LongTermMemory` 的路径参数）。
- 不为 native 模式做流式增量打印（`tool_calls` 的增量拼装需要额外一层，见 §7.3）。

---

## 3. 关键决策

| 决策 | 选择 | 理由 |
| --- | --- | --- |
| 技术路线 | **A 为主线（文本 ReAct）+ B 作为开关（原生 function calling）** | 保住手写 ReAct 的学习价值，同时让新模块的能力（schema 校验、原生 tools）能被真正用上；两种模式共用一条执行管线，代码不膨胀成两套 |
| 服务端能力 | 目标服务**支持 `tools` 参数** | native 模式可以真做，不是空壳 |
| `search()` | **注册成正式工具**，函数体从 `agent.py` 搬到 `src/function_call/tool/tools.py` | agent.py 只做编排，不放业务逻辑；工具清单统一由 ToolManager 管理 |
| 一轮几个工具 | **允许一轮多个** | 多个互不依赖的查询可以一次问完；依赖关系（如 geo→weather）仍靠 Observation 分轮解决 |
| 多工具线格式 | **多行 `Action:`**（每行一个调用） | 与既有 Thought/Action/Finish 线格式一致，模型容易稳定输出；解析器改动小 |
| 测试 | **一起改成新写法** | 回归网不能断；旧签名（`register_tool("Search","搜索工具",lambda q:...)`）已与新模块不兼容 |

---

## 4. 架构：统一抽象 ToolCall

两种模式唯一的差别是「**从模型的哪一段输出里拿到工具调用**」，其余完全共用：

```
  text 模式 ─────────►  ToolCall{name, arguments: dict}  ─────────►  ToolBridge
  (解析 Action 行)                                          └──► tool_manager.execute(name, arguments)
  native 模式 ───────►                                          └──► "Observation: ..." 文本
  (message.tool_calls)
```

- **text 模式**：`ReActSteamParser` 解析出 `Action:` 行 → JSON 参数 → `ToolCall`
- **native 模式**：`ChatCompletionMessage.tool_calls` → `json.loads(tool_call.function.arguments)` → `ToolCall`
- **`ToolBridge`**：新增的单一收口（校验、异常捕获、Observation 文案），两边共用。
  → 从根上消灭 CLAUDE.md 记录的「三套工具调用约定互相不一致」的历史坑。

---

## 5. 数据流

### 5.1 text 模式（默认）

```
user 问题
  → client.stream_chat(context)  ──►  parser.feed(delta)
       ├─ "Thought: ..."      → 累积到 parser.thought，打印
       ├─ "Action: name[...]" → 累积到 parser.actions，可多行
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
       │    → 上下文追加 assistant{tool_calls:[...]} + tool{tool_call_id, content}
       │    → 下一轮
       └─ message.tool_calls 为空 → message.content 即最终答案 → 结束
```

---

## 6. 提示词契约

### 6.1 占位符机制：不用 `str.format`

Action 示例里必然出现 JSON 花括号：

```
Action: get_latitude_and_longitude[{"name": "北京"}]
```

`str.format` 会把 `{"name": "北京"}` 当成占位符 → KeyError。因此：

- 模板使用 **`string.Template.safe_substitute`**，占位符写作 `$tools` / `$history`
- 模板里允许出现任意 JSON 花括号，不会有转义负担
- 工具清单**不直接贴 JSON Schema**，而是用自定义渲染器转成可读文本（见 §6.3），
  顺带省 token

### 6.2 text 模式模板（全文）

```
你是一个具备外部工具调用能力的智能助手。用中文回答，不要使用 Markdown（这是终端，不渲染）。

【可用工具】
$tools

【输出格式】每次回复严格只有下面两部分，不要有任何其它文字：
Thought: <你的分析：现在缺什么信息、下一步做什么>
Action: <下一步动作>

Action 只有三种可能：
1) 调用工具：Action: 工具名[{JSON参数}]
   - 一行只能调用一个工具，可以写多行 Action 表示多个调用
   - 参数必须是符合该工具参数说明的 JSON 对象，字符串用双引号
   - 例：Action: get_latitude_and_longitude[{"name": "北京"}]
2) 给出最终答案：Action: Finish[最终答案]
   - 答案用自然语言，不要在里面写 JSON
3) 现有工具确实无法满足需求：
   Action: Finish[Sorry! 我无法通过现有的外部工具执行 <具体需求>, 请为我安装或提供新的工具以满足需要, 函数的名称可以是 <new_function_name>]

【多工具规则】
- 多行 Action 表示多个**互不依赖**的调用，我会按顺序执行，并依次把结果发给你
- 如果后一个工具的入参依赖前一个的结果（例：先地理编码拿经纬度，再用经纬度查天气），
  只能先写第一个，等 Observation 回来再写第二个

【工具返回】每轮结束我会把工具结果作为 Observation: <结果> 发给你
- Observation: ERROR ... 表示上一步的调用格式或参数有问题，读懂错误后用正确的工具名/参数重试
- 收到 Observation 后继续推理，直到用 Finish[...] 收尾

【历史对话】
$history
```

### 6.3 工具清单渲染

新增 `render_tools_for_prompt(tools: ToolManager) -> str`，从 `tools.openai_tools`
（`[{"type":"function","function":{name,description,parameters}}]`）渲染成：

```
- get_latitude_and_longitude: Get the current geographic coordinates (latitude and longitude).
  参数: name(string, 必填) The name of the location. It must be English or Pinyin.
        count(integer, 选填) The number of search results to return.
```

规则：必填标 `必填`、选填标 `选填`、附上参数描述；不出现 `{` `}`。

### 6.4 native 模式模板（全文）

```
你是一个具备外部工具调用能力的智能助手。用中文回答，不要使用 Markdown（这是终端，不渲染）。

【可用工具】
$tools

需要信息时直接调用工具；拿到工具结果后给出最终答案，不要复述工具的原始输出。
```

native 模式下完整 schema 由 API 的 `tools` 参数携带，提示词里只留简短列表。

---

## 7. 组件设计

### 7.1 传输层 `MyLLMClient`

职责不变：**只负责传输与 think 过滤，不认识 ReAct 协议**。

```python
class MyLLMClient:
    def __init__(self, model=None, api_key=None, base_url=None, timeout=60, max_retries=2): ...

    def stream_chat(self, chat_history, tools=None) -> Iterator[str]:
        """发请求 + 过滤 <think> + yield 干净文本增量（text 模式用）"""

    def chat(self, chat_history, tools=None) -> ChatCompletionMessage:
        """非流式，返回整条 message（native 模式用，要拿 tool_calls）"""
```

- `_stream_with_think_filter` 保持现状（跨 chunk 标签断裂、尾部保留 7/8 字符）
- `_think_filter` 修正：返回**去掉 think 标签后的正文**，而不是 `match.group(1)`
- 重试逻辑抽成 `_with_retry(fn)`，两个方法共用：
  `APIConnectionError` / `APITimeoutError` / `RateLimitError` 退避重试，其余异常直接放弃
- `tools` 非 None 时透传给 `chat.completions.create(tools=tools)`

### 7.2 协议层 `ReActSteamParser`（仅 text 模式使用）

状态机从 5 态扩成 6 态：

```
seek → thought → action → after_action → answer → done
                        ↑______________|  (记录完一行 Action 后回到扫描下一个)
```

- **action**：记录到换行为止的一行内容 → `self.actions.append(...)` → 转入 `after_action`
- **after_action**：扫描下一个关键字
  - `Action:` → 记录一条 action，继续留在 `after_action`
  - `Finish` → 转入 `answer`
  - `Thought:` → 转入 `thought`
  - 前导换行/空白直接丢弃；非空非空白片段记为 thought
- **answer**：Finish 的括号内容按嵌套深度配对（保持现状，支持 `[]` 与 `()`）
- **done**：answer 结束后进入，流里剩余内容由 `close()` 冲刷

新增/变更的属性：

| 属性 | 变化 |
| --- | --- |
| `actions: list[str]` | **新增**，一轮可收集多个 Action |
| `action: str` | 改为 property，返回 `actions[0]`（兼容 `tests/test_react_parser.py` 现有断言） |
| `thought` / `answer` / `saw_finish` | 语义不变 |

加固两处：

1. **`Finish` 必须紧跟 `[` 或 `(`**。现状 `buf.find("Finish")` + 行首空白检查，
   会把 `Action: Finished my work` 误判成 finish 并返回垃圾答案。
   判定改为：`buf[pos+6:pos+7] in "[("`。
2. **JSON 参数里含 "Finish" 不能误判**。现状靠「Finish 前面必须只有空白」挡住
   （`not self._buf[:pos].strip()`），本设计保留该前置检查并叠加第 1 条。

### 7.3 工具桥 `ToolBridge`（新增）

```python
@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]

class ToolBridge:
    def __init__(self, tools: ToolManager): ...
    def parse_action_line(self, text: str) -> ToolCall | None: ...   # "name[{json}]" → ToolCall
    def execute(self, call: ToolCall) -> str: ...                   # 返回 observation 文本
    def execute_calls(self, calls: list[ToolCall]) -> list[str]: ...
```

`parse_action_line` 规则：

- 整串匹配 `^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(.*)\]\s*$`（沿用现有 `_parse_action` 的收紧写法）
- 括号内必须是合法 JSON **对象**；不是 → 返回 None（由调用方转成 ERROR observation）
- 工具名不在注册表 → 返回 None + 已知错误信息

`execute` 的错误文案（全部以 `ERROR ` 开头，外层再包 `Observation: `）：

| 场景 | 文案 |
| --- | --- |
| 工具名不存在 | `ERROR 未找到名为 'x' 的工具。可用工具: a, b, c` |
| 参数不是合法 JSON | `ERROR Action 参数不是合法 JSON: <片段>` |
| 参数不是 JSON 对象 | `ERROR Action 参数必须是 JSON 对象` |
| schema 校验失败（ValueError/TypeError） | `ERROR 参数不合法: <msg>` |
| 工具内部抛异常 | `ERROR 工具执行失败: <ExcType>: <msg>` |

成功时返回工具结果的字符串形式（dict/list 用 `json.dumps(ensure_ascii=False)`）。

### 7.4 业务层 `ReActAgent`

```python
class ReActAgent:
    def __init__(self, client, tool_manager=None, mode="text", max_steps=15,
                 max_retry_count=3, long_memory_dir="./", history_turns=10): ...
```

- `tool_manager=None` → 用全局 `from src.function_call.tool import tool_manager`（显式依赖，便于测试注入）
- `mode`：`"text"` | `"native"`
- `run(question)` 的分叉：

```
text 模式:
    llm_output, parser = self._run_llm_turn()        # client.stream_chat + parser.feed
    if parser.saw_finish:  → 返回 parser.answer
    calls = [c for c in (bridge.parse_action_line(a) for a in parser.actions) if c]
    if not calls and 没有 action 行:
        → 直接作答兜底（现有 _extract_plain_answer 逻辑保留）
    observations = bridge.execute_calls(calls)
    → 逐条追加 "Observation: {obs}" (role=user)

native 模式:
    message = self._llm_client.chat(self.context.context, tools=tool_manager.openai_tools)
    if not message.tool_calls:  → 返回 message.content（最终答案）
    calls = [ToolCall(tc.function.name, json.loads(tc.function.arguments)) ...]
    observations = bridge.execute_calls(calls)
    → 追加 assistant{content:"", tool_calls:[...]} + 每个 tool{tool_call_id, content}
```

native 模式的两个坑（必须遵守）：

1. `tool_calls` 消息进上下文时 `content` 用 **`""`，不能是 `None`**
   —— `Memory._calculate_single_message_tokens` 里 `self._encoder.encode(None)` 会抛异常
2. `ChatCompletionMessage` 是对象，记忆层只认 dict → 必须转成 dict 再进上下文

### 7.5 工具注册接线

- `src/function_call/tool/tools.py`：
  - 删除模块级 `print(tool_manager.to_json())`（import 就刷屏）
  - `search()` 从 `agent.py` 搬进来，按 `Args(query=Field(ParamType.STR, "...", req=True))` 注册
  - 保留 `tests/test_search.py` 依赖的 `_serpapi_client` 单例复用逻辑（原地搬，不改行为）
- `src/agent/agent.py`：显式 `import src.function_call.tool.tools  # noqa: F401` 触发注册
  （或由 `src/function_call/tool/__init__.py` 统一 import —— 二选一，见 §10 待定项）

### 7.6 `ToolManager` 单例与测试隔离

`ToolManager.__new__` 缓存 `_instance`，测试之间共享注册表。可选增加：

```python
def unregister(self, name: str) -> None: ...
```

供测试清理自己注册的假工具。若不加，测试必须使用互不重名的工具名。

---

## 8. 错误处理 / 记忆 / 上限

- **失败计数**：连续失败数；成功执行一次工具即清零（保持现有语义，CLAUDE.md 记录的历史 bug 不要回退）
- **两个独立闸门**：`max_steps`（总步数）与 `max_retry_count`（连续失败数），不合并
- **到上限时的返回值**：返回目前能拿到的最好答案（最后一段非空答案文本），拿不到则 `""`，
  并打印明确原因（是步数用尽还是连续失败超限）
- **LLM 调用失败**（返回空）：也要往上下文写一条 `Observation: ERROR ...`，
  否则模型看不到失败原因，循环只是拿同一份上下文空转（现状缺陷）
- **长期记忆**：只存 `(question, final_answer)`；`LongTermMemory` 的 dir_name 从 `"../../memory"`
  改为 `"memory"`（当前会写到仓库外；测试期望 `<dir>/memory/memory.json`）
- **`Observation` 的 role**：text 模式用 `role="user"` + `Observation: ` 前缀（沿用 ReAct 约定与现有测试断言）
- **token 计数**：native 模式的 assistant 消息带 `tool_calls`，`content` 为 `""`，
  `Memory` 只统计 content → 略微低估，可接受

---

## 9. 测试计划

| 文件 | 改动 |
| --- | --- |
| `tests/test_react_parser.py` | 保留现有 7 个用例全部不动；新增：① 一轮两个 Action 都被收集 ② `Action: Finished my work` 不误判为 finish ③ Action 行之间夹一段文字记为 thought |
| `tests/test_react_agent.py` | `make_agent` 改成新注册写法（`Args/Field` + 关键字传参）；新增：① 一轮两个工具 → 两条 Observation ② 参数非法 → `Observation: ERROR ...` ③ 「无法调用工具」的 Finish → 直接返回该答案 ④ native 模式：FakeLLM 返回带 `tool_calls` 的 message → 执行 → 下一轮返回最终答案 ⑤ native 模式：assistant 消息的 content 为 `""` 而非 `None` |
| `tests/test_function_call.py` | 不动 |
| `tests/test_search.py` | monkeypatch 目标从 `src.agent` 改到 `src.function_call.tool.tools`（函数搬家导致） |
| `tests/test_memory.py` | 不动 |

全部离线：`FakeLLM` 按脚本返回 chunk / message，工具用假实现，`tmp_path` 隔离长期记忆。

---

## 10. 分阶段实施顺序

1. **接线**：`tools.py` 去掉模块级 print、`search()` 搬家并注册、`agent.py` 触发导入；
   修 `LongTermMemory` 的 dir_name
2. **传输层**：`MyLLMClient` 改成 `stream_chat` / `chat` 两个方法，`_think_filter` 修正，
   重试抽成 `_with_retry`
3. **协议层**：`ReActSteamParser` 支持多 Action + `Finish` 加固
4. **工具桥**：`ToolCall` + `ToolBridge`，删除 `_parse_action` 的旧调用路径
5. **业务层**：`ReActAgent` 加 `mode`、改 `run()` 分叉、`__init__`/`__main__` 签名同步
6. **提示词**：两份模板 + `render_tools_for_prompt` + `string.Template` 注入
7. **测试**：改旧 + 加新，`python -m pytest` 全绿

## 11. 待定项（实现时确认）

- 工具注册触发点：放在 `src/function_call/tool/__init__.py`（谁 import 谁都有工具）
  还是放在 `agent.py`（只有 agent 有工具）。倾向前者，但 `tools.py` 会拖入
  `openmeteo_requests` / `requests_cache` 等重依赖 —— 需要确认是否接受
- `ToolManager.unregister()` 是否要加（测试隔离用）
- native 模式是否需要「流式打印」—— 本设计默认不做

## 12. 验收标准

- `python -m pytest` 全绿，且现有回归用例的 docstring 描述的 bug 没有复发
- 用假 LLM + 假工具跑通 text 模式全链路：单工具、多工具、参数非法重试、Finish 收尾、
  「无法调用工具」收尾
- native 模式全链路跑通：tool_calls → 执行 → tool 消息回填 → 最终答案
- `python -m src.agent.agent` 能起来并接受输入（需要真实 API key，不纳入自动化测试）
- 提示词里出现的每一种行格式，解析器都能解析（提示词与解析器逐字对齐）
