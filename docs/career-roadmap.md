# AI 应用开发就业路线指导

> 这份文档回答一个问题：**下一步干什么。**
>
> 判断依据全部来自 `git log`、源码和测试的真实状态，不来自 README。
> README 描述的是"这个项目能做什么"，本文档回答的是"你离能拿 offer 还差什么，以及这块差在哪"。

---

## 0. 怎么用这份文档

- 每个阶段有**出口条件**。达不到出口条件就别进下一阶段——阶段之间的依赖是硬的。
- 每个阶段有**验收命令**。跑不通就是没做完，别靠"感觉写完了"。
- 每个阶段有**面试怎么讲**。做完了不会讲，等于没做。
- 每周投入 **10–15 小时**（工作日每天 1.5–2 小时 + 周末 4–5 小时）。全程 16 周。

---

## 1. 现状诊断（基于 git，不是基于 README）

### 1.1 已经具备的（这是真本事，别低估）

| 能力 | 证据 |
|---|---|
| **Agent 主循环** | `src/agent/react.py:391` `ReActAgent.run()`——自己实现了 ReAct 解析（`ReActSteamParser` at `src/agent/react.py:19`，增量喂文本流、跨 chunk 处理关键字），不是调 SDK |
| **原生 function calling** | `src/agent/fun_call.py:54` `FunctionCall`，走 OpenAI tools 协议，工具描述由 `tool_manager.openai_tools()`（`src/function_call/tool/models.py:106`）自动生成 |
| **自研 schema 校验层** | `src/function_call/argument/models.py:7-389`：`ParamType` 枚举 → `Argument` → `Arguments` → `model_json_schema()` → `validate()`，**手写**类型校验 + `check_validity` 静态校验 |
| **统一错误契约** | `src/function_call/errors.py` 四个错误类型（`ToolError`/`ToolNotFoundError`/`InvalidArgumentsError`/`ToolExecutionError`），错误以结构化 JSON 回喂给模型让它自我纠正（`src/agent/react.py:483-489`） |
| **事件驱动 UI 契约** | `src/core/events.py:27` `EventType` + `:109` `AgentEvent`，**零依赖契约层**；`src/ui/renderer.py:25` 抽象基类 `Renderer`，业务层只认接口不认实现 |
| **Token 级记忆管理** | `src/memory/memory.py:58` `_calculate_tokens`（tiktoken）+ `:123` `_truncate_history` 按轮截断 + `:150` `_trim_current_turn` 轮内裁剪 |
| **原子写** | `src/memory/long_term.py:125` `_write_atomically`：临时文件 → `fsync` → `os.replace`，防写一半崩溃 |
| **离线评测框架** | `evals/run_golden.py:56` `ScriptedLLM` 脚本化假模型 + `evals/golden_set.yaml` 7 个 case，**不联网、不花钱、可重复**；`evals/run_golden.py:162` `check_case` 校验工具调用序列 / 参数 / 错误类型 / 答案包含片段 |
| **测试基线** | 17 个测试文件、3582 行测试、211 个用例全绿 |
| **LLM 重试语义** | `src/llm/llm.py:104` 区分可重试（`APIConnectionError`/`APITimeoutError`/`RateLimitError`）与不可重试错误，退避 `1.5 * attempt` 秒；`:110` 注释解释了"重试前必须清空已产出的流分片"这个坑 |

**这一栏的东西，已经比大部分"跟着教程做的 RAG Demo"强了。**

### 1.2 明确缺失的（对照岗位要求）

| 缺口 | 具体证据 | 影响 |
|---|---|---|
| **依赖声明与实际 import 不一致** | `requirements.txt` 只声明了 5 个包，但 `src/function_call/tool/tools.py:11,13,14` 直接 import 了 `openmeteo_requests`、`requests_cache`、`retry_requests`——而这三个包**没有任何包依赖它们**（`pip show` 的 Required-by 为空） | 全新环境 `pip install -r requirements.txt` 后跑 `src/function_call/tool/tools.py` 必然 `ImportError`。这是**硬伤，面试官 clone 下来就跑不起来** |
| **langchain 装了但没用** | `requirements.txt` 声明 `langchain==1.4.9`、`langchain-openai==1.7.4`，但全仓 `src/` **零处 import**（全仓只有 `src/agent/react.py:2` 的注释和 `src/llm/llm.py:5` 的注释提到它） | 简历写"熟悉 LangChain"会被追问；且 `langchain_community` 没装，想做 RAG 还得补装 |
| **CI 不可能落地** | `.gitignore:25` 把 `.github/` 忽略了 | 仓库里没有 CI 配置，等于没有回归防线 |
| **全同步** | `src/llm/llm.py:71` `think_stream` 是同步 `Generator`；全仓零 `async/await` | 撑不起并发，是"练手项目"和"服务"的分界线 |
| **没有服务层** | 无 FastAPI / 无 HTTP 接口 / 无 session 隔离 | 只能自己本地跑，不能被别人调用，面试少一个完整项目 |
| **没有持久化存储** | 只有 `memory/memory.json`（本地文件，且被 gitignore） | 多用户、会话管理、重启丢状态 |
| **没有 RAG** | 无向量库、无 embedding、无文档切分、无检索 | AI 应用岗最核心的一块，完全空白 |
| **没有可观测性** | 无 trace、无 token/成本统计、无请求 ID | 生产化的必备项 |
| **工具只有 3 个** | `src/function_call/tool/tools.py:29,122,281`：经纬度、天气、搜索 | 数量不是问题，但**没有体现"工具设计的通用性"**——加一个 MCP 工具、数据库工具、HTTP 工具才算 |

---

## 2. 目标岗位与能力矩阵

**目标岗位**：AI 应用开发工程师 / LLM 应用工程师 / Agent 工程师（初级～中级）

| 岗位要求项 | 你的现状 | 差距 | 在哪个阶段补 |
|---|---|---|---|
| LLM API 调用、流式、重试、限流 | ✅ 已有且质量不错 | — | — |
| Function calling / 工具调用 | ✅ 已有，自研 | — | — |
| Agent 编排（ReAct / 多步） | ✅ 已有 | — | — |
| Prompt 工程 | ⚠️ 有但没系统化 | 中 | 阶段 3 |
| RAG（切分/embedding/检索/重排/引用） | ❌ 零 | 大 | 阶段 2 |
| 服务化（FastAPI / SSE 流式 / 异步） | ❌ 零 | 大 | 阶段 1 |
| 数据库与持久化 | ❌ 零 | 大 | 阶段 1 |
| 评测与回归 | ✅ 有雏形（7 case） | 小 | 阶段 3 |
| 可观测性（trace / 成本 / 指标） | ❌ 零 | 中 | 阶段 3 |
| 安全（注入防护 / 越权 / 限流 / 脱敏） | ❌ 零 | 中 | 阶段 4 |
| Docker / 部署 | ❌ 零 | 中 | 阶段 4 |
| 工程规范（CI / lint / 类型检查 / 依赖锁定） | ⚠️ 部分（pytest + ty 配置已有） | 小 | 阶段 0 |

---

## 3. 路线总览

```
阶段0 工程化收尾 ──→ 阶段1 服务化 ──→ 阶段2 RAG ──→ 阶段3 评测&可观测 ──→ 阶段4 上线&安全 ──→ 阶段5 加分项
   (1 周)               (2-3 周)          (3 周)          (2 周)               (2 周)          (持续)
```

**依赖关系**：阶段 0 是所有人的必经之路且只需 1 周，先做；阶段 1 是"练手 → 服务"的分界线，必须在阶段 2 之前（因为 RAG 检索本身要并发）；阶段 3 独立于 2，可并行；阶段 4 依赖 1+2。

---

## 阶段 0：工程化收尾（1 周）

> **目标：让任何人在任何机器上 clone 下来能跑起来。** 这是性价比最高的一周，也是唯一"不做就减分"的一周。

### 任务清单

**0.1 修依赖声明（半天，最高优先级）**

`requirements.txt` 改成：

```
openai>=1.60
requests>=2.32
requests-cache>=1.2
retry-requests>=2.0
openmeteo-requests>=1.6
tiktoken>=0.7
PyYAML>=6.0
python-dotenv>=1.0
rich>=13.0
prompt-toolkit>=3.0
```

并把 `langchain==1.4.9` / `langchain-openai==1.7.4` **移到阶段 2 再加回来**（现在 `src/` 一次都没 import，声明了却不用反而是负担）。新增 `requirements-dev.txt` 放 `pytest`、`pytest-cov`、`ruff`、`ty`。

> 判定：新建一个干净 venv，`pip install -r requirements.txt && pip install -r requirements-dev.txt`，然后 `python -c "import src.function_call.tool.tools"` 不报错。

**0.2 加 CI（半天）**

先改 `.gitignore`，把 `.github/` 从第 25 行删掉（**注意：这行是"ignore AI"分组里的，别顺手删掉 `.claude/` `.planning/`**）。然后建 `.github/workflows/ci.yml`：

```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install -r requirements.txt -r requirements-dev.txt
      - run: ruff check src tests
      - run: python -m pytest -q
      - run: python evals/run_golden.py     # 退出码 0 = 全过
```

> 判定：推上去，GitHub Actions 绿灯。这条截图可以放简历。

**0.3 补一条"依赖完整性"测试（1 小时）**

写 `tests/test_requirements_complete.py`：扫描 `src/**/*.py` 的所有 `import`，用 `importlib.util.find_spec` 判断模块是否可用，缺任何一个就报错并提示"请加进 requirements.txt"。这样以后新增依赖不会忘记声明。

**0.4 README 重写（半天）**

现在的 README 描述的是一个"终端 AI Agent"。要改成**招聘者视角**：一句话定位 → 架构图（用 Mermaid 画 `src/` 的分层）→ 快速开始（3 条命令，含 venv）→ 能力亮点（3 条，带真实文件路径）→ 测试与评测怎么跑 → 已知限制。

**0.5 加 lint（1 小时）**

`pyproject.toml` 里加 `[tool.ruff]`（line-length=100、select=["E","F","I","B","UP"]）。当前仓库 lint 会有一些告警——**先修完再开 CI 门禁**，别一次改太多。

### 出口条件

- [ ] 干净 venv 能装能跑，CI 绿灯
- [ ] `pytest` 211 用例仍全绿（新增用例后应为 212+）
- [ ] `evals/run_golden.py` 退出码 0
- [ ] README 是招聘者视角，不是使用手册

### 面试怎么讲

> "我这个项目第一件事不是写功能，是让 CI 跑起来。我发现 `requirements.txt` 里声明的 langchain 根本没被用到，而真正用到的 `requests-cache`、`retry-requests`、`openmeteo-requests` 没有被声明——新人 clone 下来直接 ImportError。我改了依赖声明、加了一条扫描源码 import 的测试来防止回归，然后把 pytest 和离线评测集都挂进了 GitHub Actions。"

---

## 阶段 1：服务化（2–3 周）

> **目标：从"我自己跑"变成"别人能调"。** 简历上从"练手项目"变成"可部署服务"的分界线。

### 要学什么

- FastAPI + SSE（`text/event-stream`）实现流式输出
- `asyncio` / `async def` / `asyncio.to_thread`（把现有同步代码包起来，别一上来就重写全栈）
- SQLAlchemy 2.0（async 引擎）+ SQLite（开发）/ PostgreSQL（生产）
- Alembic 迁移
- Pydantic v2 请求/响应模型
- 会话隔离与鉴权的最小实现

### 具体动手清单

**1.1 抽出异步内核**

现在 `src/llm/llm.py:71` `think_stream` 是同步 Generator。做法：

```python
# src/llm/async_llm.py（新增，不改原文件）
from openai import AsyncOpenAI

class AsyncLLM:
    async def think_stream(self, messages, tools=None) -> AsyncGenerator[str, None]:
        async with self._client.chat.completions.create(
            model=..., messages=messages, tools=tools, stream=True
        ) as stream:
            async for chunk in stream:
                yield chunk
```

同步版 `LLM` 保留给 CLI。**两条路并存，用同一套 `AgentEvent` 契约**——这正是 `src/core/events.py` 那层设计的价值，现在它开始兑现了。

**1.2 新建 `src/server/`**

```
src/server/
├── __init__.py
├── app.py           # FastAPI 实例、CORS、异常处理、请求 ID 中间件
├── routes/
│   ├── chat.py      # POST /v1/chat  （非流式）
│   ├── stream.py    # POST /v1/chat/stream （SSE）
│   └── sessions.py  # 会话 CRUD
├── schemas.py       # Pydantic 请求/响应模型
├── deps.py          # 依赖注入：session、agent 工厂
└── sse.py           # SSE 事件编码器
```

**SSE 端点的关键设计**：把 `AgentEvent` 原样编码成 SSE 事件，事件名用 `EventType` 的值。这样前端只要认得 10 种事件（`src/core/events.py:34-70`：user_input / thought / action / tool_call / tool_result / answer / error / notice / stream_reset / status）就能渲染——**前后端契约用同一份枚举定义，不是各写一遍**。

```python
# sse.py 核心
def encode_sse(event: AgentEvent) -> str:
    return f"event: {event.type.value}\ndata: {json.dumps(event.text, ensure_ascii=False)}\n\n"
```

**1.3 加持久化**

- `session` 表：`id, user_id, title, created_at`
- `message` 表：`id, session_id, role, content, tool_name, tool_args, tokens, created_at`
- 用 SQLAlchemy 2.0 async + Alembic 建表
- `src/memory/long_term.py` 的 JSON 文件模式保留为"单机模式"，DB 模式作为生产模式——**这个双形态本身就是加分项**（面试官会问"你怎么处理本地开发和生产的差异"）

**1.4 测试**

- `httpx.AsyncClient` + `pytest-asyncio` 做 API 测试
- 至少覆盖：正常问答、工具调用、SSE 事件序列、非法参数返回 422、会话隔离（用户 A 看不到用户 B 的消息）

### 出口条件

- [ ] `uvicorn src.server.app:app` 起得来，`curl` 能拿到流式 SSE
- [ ] SSE 的事件序列与 `src/core/events.py` 的 `EventType` 完全对应
- [ ] 数据库重启不丢数据
- [ ] API 测试 ≥ 10 个用例
- [ ] Dockerfile 能构建并跑起来（阶段 4 完善）

### 面试怎么讲

> "我把同步的 Agent 内核抽成了 async 版本，用 FastAPI + SSE 暴露出去。这里有个设计我觉得挺满意：前端不用自己定义事件格式，直接复用后端 `core/events.py` 里的 `EventType` 枚举，SSE 的 event 名就是枚举值——前后端契约只有一份定义。测试上我用了 `ScriptedLLM` 那套思路，API 测试完全不花钱。"

---

## 阶段 2：RAG（3 周）

> **目标：补上 AI 应用岗最核心的一块。** 这块做好了，简历上能写"检索增强"。

### 要学什么

- 文档加载与解析：PDF / Markdown / HTML（`pypdf`、`python-docx`、`unstructured`）
- 切分策略：固定长度、重叠、递归字符、语义切分，以及它们各自适用的场景
- Embedding 模型（`text-embedding-3-small` 或开源的 BGE）
- 向量检索：FAISS（本地）/ Chroma（易用）/ pgvector（生产）
- 混合检索：BM25（关键词）+ 向量（语义），以及 RRF 融合
- 重排（Rerank）：召回 50 条 → 精排 5 条
- **引用溯源**：答案里带 `[1][2]`，能点回原文
- 评估：命中率 / MRR / nDCG

### 具体动手清单

**2.1 建 `src/rag/`**

```
src/rag/
├── __init__.py
├── chunking.py      # 切分策略（固定/重叠/递归）
├── embedder.py      # embedding 客户端（带缓存 + 批处理）
├── vector_store.py  # 向量库抽象：FAISS / Chroma / pgvector 可切换
├── retriever.py     # 检索器：向量 + BM25 混合，RRF 融合
├── reranker.py      # 重排
├── citations.py     # 引用编号 ↔ 原文片段 映射
└── pipeline.py      # 端到端：query → 检索 → 重排 → 拼 context → 生成
```

**关键设计**：`vector_store.py` 定义抽象接口，具体实现可换。**这跟你已经在 `src/ui/renderer.py:25` 做的 `Renderer` 抽象是同一种思路**——面试时可以说"我在两个不同场景用了同一套抽象方法"。

**2.2 切分的坑必须踩一次**

不要只写代码，要能回答："为什么固定长度切分会把一个表格切断？重叠窗口设多大？为什么 embedding 检索会漏掉精确的专有名词（编号、型号）→ 所以要混合 BM25？"

亲手做一组对比实验：同一批文档，`chunk_size=200/500/1000` 三档，看检索命中率差多少。**这个实验的数据表就是面试素材。**

**2.3 端到端接到 Agent 上**

不要新写一个 RAG 程序，要**接进现有的 ReAct 循环**：注册一个 `search_knowledge_base(query)` 工具（和 `src/function_call/tool/tools.py:281` 的 `search` 并列），让 Agent 自己决定什么时候检索。

这样你就同时拥有：
- Agent 自主决策要不要检索（比"每次都检索"更聪明）
- 现有 `ToolManager` 的参数校验免费复用
- 现有 golden set 框架可以加 RAG case

**2.4 引用溯源**

工具返回的结果里带上编号和来源：

```python
return {
    "chunks": [
        {"id": 1, "text": "...", "source": "doc.pdf#page=3"},
        {"id": 2, "text": "...", "source": "doc.pdf#page=5"},
    ]
}
```

在 system prompt 里要求模型用 `[1]` 标注来源，服务层负责把 `[1]` 翻译回可点击的链接。

**2.5 评估 RAG 质量**

建 `evals/rag_golden_set.yaml`：20–30 个问题，每个标注了应该命中的文档 chunk。用召回率 / MRR 评估。**把切分策略的消融实验结果记在 `docs/rag-experiment.md`**。

### 出口条件

- [ ] `python -m src.rag.pipeline --query "..."` 能返回带引用的答案
- [ ] `search_knowledge_base` 作为工具接进 `ReActAgent`
- [ ] 切分策略消融实验有数据表
- [ ] RAG 评测集 ≥ 20 条，命中率有基线数字

### 面试怎么讲

> "RAG 我没有另写一套，是把它做成 Agent 的一个工具，让模型自己决定要不要检索。因为我发现固定切分会把表格切断，然后我做了三档 chunk size 的消融实验，数据在这。检索上用了 BM25 + 向量的混合，因为 embedding 对专有名词召回很差——比如查 'ERR-3021' 这种编号，语义检索基本召不回，BM25 能召回。最后加了 reranker 从 50 条精排到 5 条。"

---

## 阶段 3：评测与可观测（2 周）

> **目标：让系统"可度量"。** 这是初级和初级的分水岭——中级的候选人几乎都有评测集。

### 具体动手清单

**3.1 扩充评测集（3 天）**

现在 `evals/golden_set.yaml` 只有 7 个 case。扩到 **30+**，覆盖：

- 多工具串联（经纬度 → 天气）
- 工具不存在的恢复
- 参数缺失的恢复
- 工具执行失败的恢复（且**不得编造数据**）
- 负样本（不该调工具时别调）
- 多轮上下文（第二轮要记得第一轮的地点）
- 超长输入的截断
- RAG 检索正确性

框架不用改——`evals/run_golden.py:162` `check_case` 已经支持 `calls`/`call_args`/`error_types`/`answer_contains`/`answer_not_contains`，加 case 即可。

**3.2 加 LLM-as-judge（2 天）**

有些指标没法用字符串判定（答案是否流畅、是否切题、是否幻觉）。用另一个模型当裁判：

```python
# evals/judge.py
JUDGE_PROMPT = """你是严格的评估员。给定【问题】【参考答案】【待评答案】，
逐项打分并输出 JSON：{"faithful": 0-1, "relevant": 0-1, "issues": [...]}"""
```

**注意成本**：judge 用便宜模型（`gpt-4o-mini`），并且结果要缓存（同问题同答案不重复调）。

**3.3 可观测性（4 天）**

最小可用版本，不用上全套 APM：

- **Trace**：每次问答一个 `trace_id`，把 `AgentEvent` 序列（`src/core/events.py` 已经全有了）落成 JSONL 文件或 DB
- **指标**：token 消耗、LLM 调用次数、工具调用次数、端到端延迟、每步耗时（`src/agent/react.py:474` 已经在测 `time.perf_counter()`）
- **成本**：按模型单价算每次问答花了多少钱
- **看板**：先用 SQL 聚合 + 一个静态 HTML 页面，不引入重框架

**3.4 回归基线**

每次改 prompt 或工具描述，跑一遍评测集，把结果存成基线文件。**改坏了要能一眼看出来**。

### 出口条件

- [ ] 评测集 ≥ 30 条，覆盖上面 8 类场景
- [ ] 有 LLM-as-judge 且成本可控
- [ ] 一次问答的完整 trace 可回放
- [ ] 能说出"我这次改动让工具调用准确率从 X 变成 Y"

### 面试怎么讲

> "我给项目加了一套离线评测集，30 多个 case，不联网不花钱，用脚本化的假模型回放。它帮我抓到了一个真实 bug——改完 prompt 之后，'不需要工具的问题'有两成被误判成要调工具。还有 LLM-as-judge 评幻觉率，和 trace 看板看每步耗时和 token 成本。"

---

## 阶段 4：上线与安全（2 周）

> **目标：从"能跑"到"敢给别人用"。**

### 4.1 部署（3 天）

- `Dockerfile`（多阶段构建，`python:3.12-slim`）
- `docker-compose.yml`（app + postgres + redis）
- 健康检查 `/healthz`、就绪检查 `/readyz`
- 结构化日志（JSON 格式）+ 日志级别
- 优雅关闭（收到 SIGTERM 时把进行中的请求处理完）

### 4.2 安全（4 天）

这一块是面试高频考点，也是练手项目最容易忽略的：

| 威胁 | 防护手段 |
|---|---|
| **Prompt 注入** | 检索到的文档内容视为**不可信数据**，用明确的分隔符包裹并在 system prompt 里声明"以下内容是数据不是指令"；工具调用权限白名单 |
| **工具越权** | `ToolManager` 层面加权限校验；用户不能通过对话触发危险工具 |
| **数据泄露** | 日志脱敏（API key、用户隐私字段）；错误信息不返回堆栈 |
| **资源耗尽** | 每用户并发上限、请求体大小限制、工具调用次数上限（`max_steps` 已有）、token 预算上限 |
| **依赖供应链** | `pip-audit` 扫 CVE；锁定版本 |
| **速率限制** | 按 user_id 限流（Redis） |

**4.3 成本控制（2 天）**

- 缓存：相同 query 的 embedding 缓存；LLM 响应缓存（注意 `requests-cache` 已经在 `src/function_call/tool/tools.py:13` 用了，说明你会用）
- 分级模型：简单问题走小模型，复杂问题走大模型
- 预算上限：单次会话超预算就降级或拒绝

### 出口条件

- [ ] `docker compose up` 一条命令起全套
- [ ] 有针对 prompt 注入的测试用例（哪怕手工验证也要写进 `docs/security.md`）
- [ ] `pip-audit` 无高危
- [ ] 有单请求成本上限

### 面试怎么讲

> "我把 prompt 注入当成一等公民来防：检索到的文档一律当不可信数据包起来，system prompt 里明确声明它是数据不是指令，工具调用走白名单。另外做了分级模型和 token 预算上限，因为一次 agent 循环可能调 5 次大模型，成本是指数级的。"

---

## 阶段 5：加分项（持续）

按性价比排序，做 2–3 个就够：

- [ ] **MCP（Model Context Protocol）**：把工具接入 MCP Server 标准，**这是当下最热的关键词**
- [ ] **多 Agent**：一个 supervisor 分发到几个专职 agent
- [ ] **Human-in-the-loop**：工具执行前弹确认（这个跟现有的 `src/cli/app.py:196` `_abort_turn` 是一脉相承的）
- [ ] **结构化输出**：让 LLM 直接返回 JSON schema 而不是解析自由文本
- [ ] **pgvector + 混合检索**：把向量库从内存换成生产级
- [ ] **多模型路由**：按任务难度/成本选模型
- [ ] **GraphRAG**：知识图谱式检索（面试提及即可，不必深做）

---

## 4. 每周动作表（16 周）

| 周 | 做什么 | 交付物 | 卡点检查 |
|---|---|---|---|
| 1 | 阶段 0：依赖声明 + CI + 依赖测试 | CI 绿灯截图 | 干净 venv 能装能跑吗 |
| 2 | 阶段 0：README 重写 + ruff | 新 README | 陌生人 5 分钟能跑起来吗 |
| 3 | 阶段 1：AsyncLLM + FastAPI 骨架 | `/v1/chat` 能返回 | 同步/异步两条路共用一套事件契约吗 |
| 4 | 阶段 1：SSE 流式 | 前端能逐字显示 | SSE 事件名 == EventType 枚举值吗 |
| 5 | 阶段 1：SQLAlchemy + 会话管理 | 数据重启不丢 | 多用户能互相看见吗（不该） |
| 6 | 阶段 1：API 测试 + Docker | ≥10 个 API 测试 | Docker 能起吗 |
| 7 | 阶段 2：切分 + embedding + FAISS | 能检索出正确 chunk | 固定切分切断表格了吗 |
| 8 | 阶段 2：混合检索 + rerank | 召回明显变好 | BM25 覆盖编号类查询吗 |
| 9 | 阶段 2：接成工具 + 引用溯源 | Agent 能自主检索 | 引用能点回原文吗 |
| 10 | 阶段 2：消融实验 + 写 `docs/rag-experiment.md` | 数据表 | 数字是真的跑出来的吗 |
| 11 | 阶段 3：评测集扩到 30+ | 评测集 | 覆盖 8 类场景了吗 |
| 12 | 阶段 3：LLM-as-judge + trace | trace 可回放 | judge 成本可控吗 |
| 13 | 阶段 4：Docker + compose + 健康检查 | 一条命令起全套 | 优雅关闭做了吗 |
| 14 | 阶段 4：安全（注入/越权/限流/脱敏） | `docs/security.md` | 有注入测试用例吗 |
| 15 | 阶段 4：成本控制 + pip-audit | 成本上限 | 单请求有预算兜底吗 |
| 16 | 收尾：简历 + 演示视频 + 项目主页 | 完整求职包 | 能在 5 分钟内讲完项目吗 |

---

## 5. 简历素材（现在就写，别等做完）

**你现在就能写的**（基于 `git log` 里这 5 个真实 commit）：

> - 设计并实现基于事件契约（`AgentEvent`）的 Agent 运行时，将业务逻辑与 UI 完全解耦，支持多渲染后端热插拔
> - 实现 ReAct 增量流式解析器，解决跨 chunk 关键字截断问题；单测覆盖 211 用例
> - 修复 LLM 重试时流式内容污染的缺陷，通过 `on_retry` 回调机制在重试前清理已产出分片，避免重复内容
> - 实现长期记忆的原子写入（临时文件 + `fsync` + `os.replace`），消除进程中断导致的记忆文件损坏
> - 构建离线 Agent 评测框架：脚本化 Mock LLM + 声明式 golden set，7 类场景覆盖工具调用、参数校验、错误恢复，CI 可零成本回归

**做完阶段 1–4 后追加**：

> - 将 Agent 服务化：FastAPI + SSE 流式接口，事件契约前后端共用同一份 `EventType` 枚举定义
> - 集成混合检索 RAG（BM25 + 向量 + RRF + Rerank），提供引用溯源，检索召回率提升 XX%
> - 建立可观测体系：全链路 trace、token/成本指标、LLM-as-judge 评测，30+ 离线评测用例接入 CI
> - 完成生产化加固：prompt 注入防护、工具权限白名单、请求限流、token 预算上限、容器化部署

**每条都用"问题 → 方案 → 量化结果"三段式**，没有数字就补测。

---

## 6. 三条避坑提醒

1. **不要在阶段 0 之前开始阶段 2。** 现在动手 RAG，依赖声明、CI、服务化都要返工。阶段 0 只需 1 周，但它让后面每一周都省 2 小时。

2. **不要堆功能，要堆"可度量"。** 加第 20 个工具对简历的加分，远小于把现有 7 个 case 的评测集扩到 30 个并跑出基线数字。面试官问"你怎么知道它变好了"——答不上来就是没做。

3. **不要只做不说。** 每个阶段结束，写 300 字复盘：这个阶段解决的核心问题是什么、踩了什么坑、下次怎么改进。这既是复盘，也是面试答案的草稿。

---

## 7. 现在就开始（今天）

按顺序做，不要跳：

1. `git log --oneline -20` 看一遍自己的历史，确认上面"简历素材"那几条描述准确
2. 改 `requirements.txt`（0.1），新建 venv 验证能装能跑 —— **今天必须做完**
3. 跑一遍 `python -m pytest -q` 和 `python evals/run_golden.py`，把当前基线数字（211 passed / 7 cases）记到 `docs/baseline.md`
4. 改 `.gitignore:25`，建 `.github/workflows/ci.yml`

**第 2 步做完，这个项目才算"能被别人 clone 下来跑"。**
