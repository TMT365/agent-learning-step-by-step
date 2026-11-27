# Golden Set —— AI Agent 离线评测集

## 是什么

一批**固定的、有已知正确答案**的样例。每条 case 描述一次完整的交互：

```
用户输入 → 模型应该调哪些工具 → 工具返回什么 → 模型应该怎么回答
```

判定不靠字符串全等，而是靠一组**可判定的 checker**：工具调用序列、调用参数、最终答案包含哪些片段、错误分类是否正确。

作用是给 agent 开发装一张**回归网**：改了 prompt / 工具描述 / 错误处理之后，跑一遍就知道有没有把原来做对的事情做坏。

## 怎么跑

```bash
python evals/run_golden.py            # 跑全部 case
python evals/run_golden.py -v         # 失败时打印 agent 的完整日志
python evals/run_golden.py --file evals/golden_set.yaml
```

也接进了 pytest：

```bash
python -m pytest tests/test_golden_set.py -q
```

退出码：全通过 = 0，有失败 = 1（可以直接挂到 CI 上）。

## 特点

- **离线**：工具的实现被换成脚本里的返回值，但 **schema 不变**，所以参数校验是真的在跑。
- **不花钱**：用 ScriptedLLM 顶替真实 LLM，模型的动作按 `script` 回放。
- **可重复**：没有随机性，同一份文件每次跑结果一样。
- **不污染仓库**：跑 case 时切到临时目录（长期记忆会写 `cwd/memory/memory.json`）。

所以它测的是**你的代码逻辑对不对**，不是**模型聪不聪明**。

## 文件格式

`evals/golden_set.yaml`：

```yaml
cases:
  - id: fc_weather_beijing
    desc: 天气查询的标准链路
    input: 北京现在天气怎么样？
    script:                      # 模型每一轮的动作，按顺序
      - call: {name: get_latitude_and_longitude, args: {name: Beijing}}
        returns: {latitude: 39.9042, longitude: 116.4074}   # 工具返回
      - call: {name: get_weather, args: {...}}
        returns: [{temperature_2m: "12.3 °C"}]
      - answer: 北京现在气温约 12.3 ℃。   # 模型这一轮直接给最终回答
    expect:                      # 判定条件，全满足才算通过
      calls: [get_latitude_and_longitude, get_weather]     # 工具调用序列
      call_args: [{name: Beijing}, {...}]                  # 每次调用的参数
      answer_contains: ["12.3"]                            # 回答必须包含
      answer_not_contains: ["39.90"]                       # 回答不能包含
      error_types: [tool_not_found]                         # 期望的错误类型
```

`script` 里的 `error` 用来模拟工具失败：

```yaml
      - call: {name: get_latitude_and_longitude, args: {name: Beijing}}
        error: {type: RuntimeError, message: "Geocoding API 调用失败"}
```

`error_types` 可选值（对应 `src/function_call/errors.py`）：
`tool_not_found` / `invalid_arguments` / `tool_execution_failed` / `invalid_json` / `unexpected_error`。

## 当前覆盖了什么（v1）

| case | 测什么 |
|---|---|
| `fc_weather_beijing` | 工具依赖链：先查坐标再查天气，答案要用工具结果 |
| `fc_geo_only` | 工具选择的最小化：不该多调工具 |
| `fc_search` | 需要外部信息时才搜索 |
| `fc_tool_not_found_recovery` | 工具名写错 → 回喂 `tool_not_found` → 模型改调正确的工具 |
| `fc_invalid_arguments_recovery` | 参数缺字段 → 回喂 `invalid_arguments` → 模型补齐后重试 |
| `fc_tool_execution_failure` | 工具自己挂了 → `tool_execution_failed`，且模型不许编造数据 |
| `fc_no_tool_needed` | 负样本：普通问答不调任何工具 |

## 加 case 的规矩

1. **一条 case 只测一件事**，失败时才看得懂是哪坏了。
2. **必须有负样本**：不该调工具时别调、工具失败时别编数据。只测正常路径的评测集是自欺欺人。
3. **tool 名写错/参数错/工具挂，是三种不同的错**，要各有 case 覆盖。
4. 优先加**你最近改过的地方**——评测集的价值在于防回归。

## 下一步（还没做）

- **联网 case**：用真实 LLM + 真实工具测「模型面对我的工具描述会不会选对工具」。这一类要花钱、要联网，判定也更松（答案不唯一），单独放一套。
- **ReAct 文本协议**的 case：现在 v1 只覆盖 function call 模式的 agent。
- **步数 / token 预算**维度的 checker（`max_steps`）。

## 和 pytest 的关系

- `tests/` 里是**单元测试**：测单个函数/单个行为。
- `evals/` 里是**评测**：测一整条链路的行为是否还符合预期。

两者都要跑：`python -m pytest tests -q` && `python evals/run_golden.py`
