# Git 提交信息（commit message）写作参考

> 目标：**不用想，随手就能写出别人看得懂的提交信息。**
> 判断标准：半年后你自己 `git log` 一眼能看懂这行改了什么；同事 `git blame` 到这行能立刻明白为什么改。

---

## 0. 先记住这一条公式

```
<type>(<scope>): <subject>
```

例：

```
fix(function_call): 工具参数校验失败时返回 invalid_arguments 而不是 ValueError
```

主体（subject）写**做了什么**；如果你觉得还需要解释**为什么**，就补一段 body。

---

## 1. 常用 type（类型）

| type | 什么时候用 | 例子 |
|---|---|---|
| `feat` | 新增功能 | `feat(search): 新增 SerpAPI 搜索工具` |
| `fix` | 修 bug | `fix(weather): 修复 WEATHER_UNITS 未定义导致工具崩溃` |
| `refactor` | 重构，**行为不变** | `refactor(agent): 把工具调用统一收敛到 ToolManager.execute` |
| `test` | 只动了测试 | `test(function_call): 补充 description 清洗的回归用例` |
| `docs` | 只动了文档 | `docs: 补充 git commit 写作指南` |
| `perf` | 性能优化 | `perf(memory): 历史裁剪改成增量更新 token 计数` |
| `style` | 只改格式（空格/命名/格式化） | `style: 统一使用 4 空格缩进` |
| `refactor!` / `feat!` | **破坏性变更** | `feat(api)!: execute() 改为抛 ToolError 而不是返回错误字符串` |
| `chore` | 杂事（依赖、配置、脚本） | `chore: 添加 pytest 配置到 pyproject.toml` |
| `ci` | CI 配置 | `ci: 在提交前跑 pytest` |
| `revert` | 回滚 | `revert: 回滚 "fix(weather): ..."` |

> **判断诀窍**：看的是**这次改动的意图**，不是改了哪些文件。
> 改了 3 个文件但都是修 bug → `fix`。改了 1 个文件但加了新功能 → `feat`。

---

## 2. scope（影响范围）

scope 写**模块/目录**，让 `git log --grep` 更好用。

本项目推荐的 scope：

| scope | 对应目录 |
|---|---|
| `function_call` | `src/function_call/`（工具、参数体系、错误） |
| `agent` | `src/agent/`（react / fun_call / base） |
| `llm` | `src/llm/` |
| `memory` | `src/memory/` |
| `tests` | `tests/` |
| `scripts` | `scripts/` |
| `evals` | `evals/`（golden set） |
| `docs` | `docs/` |

规则：
- 改动集中在一个模块 → 写这个模块。
- 改动横跨多个模块但属于一件事 → 写最核心的那个，或者干脆不写 scope（`fix: ...`）。
- **不要为了凑而乱写 scope**，`fix(ui)` 这种和代码对不上的比不写更糟。

---

## 3. subject（标题）怎么写

### 五条硬规则

1. **祈使句开头**：`修复…` / `新增…` / `把…改成…`，不要 `修复了…`（`了` 是废话）。
2. **不要句号结尾**。
3. **长度控制在 50 个字符左右**（中文 25 字左右），太长会被截断显示。
4. **英文小写开头**（如果用英文写）。
5. **只写一件事**。

### subject 模板（挑一个用）

| 模板 | 例子 |
|---|---|
| `fix: <哪里> 出什么问题了>` | `fix: WSL 下 cd 到项目目录偶发 No such file or directory` |
| `feat: <新增了什么能力>` | `feat: 新增 SerpAPI 搜索工具并接入 ToolManager` |
| `refactor: <把什么改成什么>` | `refactor: 把工具序列化统一到 ToolManager._to_json` |
| `perf: <哪里快了多少>` | `perf: 长期记忆裁剪不再每轮重算 token` |
| `test: <补了什么覆盖>` | `test: 补充工具错误分类的 21 个回归用例` |

### ❌ 反例 vs ✅ 正例

```
❌ update code
❌ fix bug
❌ 修改工具相关文件
❌ WIP
❌ 优化了一点点
✅ fix(function_call): 工具名写错时返回 tool_not_found 而不是 KeyError
✅ refactor(agent): 去掉 tool 消息的二次 json.dumps，避免双重编码
✅ feat(search): 新增 SerpAPI 搜索工具，支持 answer_box 与 organic_results
✅ test(react): 长期记忆改为隔离到临时目录，避免污染仓库
```

---

## 4. body（正文）写什么

**只在"为什么"不明显时才写。** 格式：标题空一行，然后正文；正文和 footer 之间空一行。

正文回答三个问题：

1. **为什么改**（背景 / bug 现象）
2. **改了什么**（关键取舍）
3. **影响范围**（有没有破坏性变更、要不要注意）

### 例子

```commit
fix(function_call): 工具名写错时返回 tool_not_found 而不是 KeyError

以前 execute() 里直接 `self._func_index[name]`，工具名写错会抛一个
裸的 KeyError。agent 层只能笼统地知道"失败了"，不知道是工具名错了
还是参数错了，模型没法据此改写下一次调用。

现在统一走 ToolError 子类：

- ToolNotFoundError  → tool_not_found
- InvalidArgumentsError → invalid_arguments
- ToolExecutionError → tool_execution_failed

InvalidArgumentsError 同时继承 ValueError，老代码里
pytest.raises(ValueError) 的断言不用改。

影响：execute() 的失败路径从"抛 KeyError"变成"抛 ToolError 子类"，
直接调用 execute 的地方需要改成捕获 ToolError。
```

### 让 diff 帮你写 body

```bash
git diff --staged              # 看完整改动
git diff --staged --stat       # 只看文件清单和行数
```

经验：**改动超过 3 个文件、或者 diff 超过 50 行，就应该写 body。**

---

## 5. footer（脚注）

写在正文后空一行。

| 写法 | 用途 |
|---|---|
| `BREAKING CHANGE: <说明>` | 破坏性变更（必须写，说明怎么迁移） |
| `Refs: #123` / `Closes #123` | 关联 issue |
| `Co-authored-by: Name <email>` | 共同作者 |

破坏性变更的例子：

```commit
feat(function_call)!: execute() 失败时改为抛 ToolError 子类

BREAKING CHANGE: 以前 execute() 参数非法时抛 ValueError、工具名不存在时抛 KeyError，
现在统一抛 src.function_call.errors 下的 ToolError 子类。
调用方需要改成 `except ToolError as e:` 并用 e.kind 判断错误类型。
```

---

## 6. 本项目里可以直接抄的 commit 模板

这几条是按本项目真实改动写的，直接拿去改改就能用：

```commit
feat(function_call): 新增 ToolError 错误体系与 search 搜索工具

工具层之前只有裸的 ValueError / KeyError，agent 侧无法区分
"工具名错了 / 参数错了 / 工具自己挂了"，模型拿到的错误信息没法指导它重试。

- 新增 src/function_call/errors.py：ToolError 及三个子类
- ToolManager.execute() 把失败翻译成对应子类
- tools.py 新增 search 工具（SerpAPI），延迟导入 + 可注入，方便离线测试
```

```commit
fix(weather): 修复 WEATHER_UNITS 未定义导致天气工具必然崩溃

WEATHER_UNITS 原来写在 WeatherParams 类体里，而 get_weather 是模块级函数，
运行时直接 NameError —— 天气工具实际上从来没成功执行过。
把常量移到模块级。
```

```commit
fix(agent): 去掉 tool 消息的二次 json.dumps，避免双重编码

工具函数内部已经 json.dumps 过一次，agent 层再 dumps 一次，
模型收到的是「JSON 的 JSON」，解析成本高且容易出错。
改成工具层返回原生对象，序列化统一由 ToolManager.execute() 负责。
```

```commit
refactor(function_call): description 清洗新增识别 '----' 分隔行

docstring 里习惯在 Args: 之前用 '----' 分隔描述和参数说明，
这一行之前会混进 description，而 description 是给模型看的。
在保留「收集到 Args:/Return: 为止」原逻辑的基础上，额外丢弃末尾的 '----' 和空白。
```

```commit
test: 修复重构后失效的遗留用例并补充工具调用回归网

tests/test_react_agent.py 与 tests/test_search.py 是重构前写的，
还对着已经不存在的 API（register_tool 旧签名、模块级 search），全部失败。

- 按新架构重写：全局 tool_manager + Args 参数体系
- 长期记忆用 monkeypatch.chdir 隔离到临时目录，不再污染仓库
- 新增 tests/test_agent_tool_calling.py：description 清洗、载荷解码、错误分类

pytest: 75 passed
```

```commit
docs: 补充 git commit message 写作指南
```

---

## 7. 速查命令

```bash
# 看看现在改了什么
git status
git diff                 # 未暂存
git diff --staged        # 已暂存

# 只提交一部分改动（推荐，交互式选块）
git add -p

# 改上一次提交的信息（还没 push 的时候）
git commit --amend

# 撤销上一次提交但保留改动
git reset --soft HEAD~1

# 撤销上一次提交并丢弃改动（危险）
git reset --hard HEAD~1

# 看历史
git log --oneline
git log --oneline --graph --all
git log --grep="function_call"       # 按关键词找

# 看某一行是谁、什么时候改的
git blame src/function_call/tool/models.py
```

---

## 8. 提交前的自查清单

- [ ] 一次提交只做一件事
- [ ] 有 `type`，类型选对了
- [ ] subject 说清"做了什么"，没说清"为什么"就补 body
- [ ] 没有 "update" / "fix bug" / "WIP" 这类没信息量的词
- [ ] diff 超过 50 行 → 写了 body
- [ ] 有破坏性变更 → 写了 `BREAKING CHANGE:`
- [ ] 跑过一次测试，把结果写进 body（比如 `pytest: 75 passed`）

---

## 9. 实战：一次大改动怎么拆成几个 commit

一次重构通常会同时改十几个文件。**别一把 `git add .` 全提交了**，拆开更好回滚、更好 review。

以本项目最近这次「单文件 ReAct 重构成 src/ 四层包 + function_call 改造」为例，拆成 5 个：

```bash
# ① 先把包骨架提交了（结构先行，单独一个 commit 好回滚）
git add src/__init__.py src/llm src/memory
git commit -m "refactor: 把 llm 与 memory 从单文件拆成独立包"

# ② 工具层：参数体系 + 注册 + 错误分类
git add src/function_call
git commit -m "feat(function_call): 新增 ToolError 错误体系与工具注册中心"

# ③ agent 层：function call 闭环
git add src/agent
git commit -m "feat(agent): 新增 function call 模式的 Agent"

# ④ 测试：跟着被测代码走，单独一个 commit 也行
git add tests
git commit -m "test: 补充 function_call 与 agent 工具调用的回归用例"

# ⑤ 文档 / 评测集
git add docs evals scripts
git commit -m "docs: 补充 commit 写作指南与 golden set 评测集"
```

注意几点：

- **顺序有讲究**：先结构、后实现、再测试、最后文档。反过来（先写测试）也能，但中间那些 commit 会处于"红"状态。
- 如果某个文件同时属于两次改动（比如 `src/agent/fun_call.py` 既改了结构又改了逻辑），用 `git add -p` 拆开逐块暂存。
- 想撤回刚才那条但保留改动：`git reset --soft HEAD~1`。
- 实在懒得拆，就老老实实写 body 说明"这次改了什么、为什么"。**拆不好就写清楚**，比糊成一坨强。

---

## 10. 一句话总结

> **标题写"做了什么"，正文写"为什么"。**
> 提交信息是写给三个月后的你和同事看的，不是写给 Git 看的。
