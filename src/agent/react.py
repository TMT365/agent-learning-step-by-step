"""
古法模拟 Agent 的 ReAct 模式和多轮对话后的记忆存储，暂时不使用 langchain. Thought -> Action -> Observation
智能体将不断重复这个 Thought -> Action -> Observation 的循环，将新的观察结果追加到历史记录中，形成一个不断增长的上下文，直到它在Thought中认为已经找到了最终答案，然后输出结果。这个过程形成了一个强大的协同效应：推理使得行动更具目的性，而行动则为推理提供了事实依据。
"""

# python -m src.cli.react_app
import re, json, time
from typing import Any
from src.core.events import (
    EventType,
)
from src.memory import Memory, LongTermMemory
from src.tools.tool import tool_manager, ToolError
from src.llm import LLM
from .base import Agent, EventSink

Event = tuple[str, str]   # ("thought" | "action" | "answer" | "finish" | "raw", text)

class ReActSteamParser:
    """
    把 ReAct 的纯文本流解析成事件流（协议层）。

    职责：识别 Thought: / Action: ，
    除了事件流之外，它还会把解析结果**累积**在实例属性上（thought / action / answer / saw_finish），
    这样业务层就不需要再用正则把同一份文本重新解析一遍（以前是两套解析，容易对不上）。
    """

    _THOUGHT = "Thought:"
    _ACTION = "Action:"
    _FINISH = "Finish"

    def __init__(self):
        self._buf = ""          # 用来作为 chunk 分隔符的缓冲区
        self._state = "seek"    # seek -> thought -> action -> answer -> done
        self._bracket = ""      # Finish 用的开括号 "[" 或 "("
        self._depth = 0         # 同类型括号的嵌套深度
        # 累积的解析结果（业务层直接用这三个属性就够了）
        self.thought = ""       # 累积的思考过程
        self.action = ""        # 累积的行动（工具名[参数]）
        self.answer = ""        # 累积的最终答案（纯文本，不含括号）
        self.saw_finish = False # 有没有看到 Finish[...]

    def feed(self, piece: str) -> list[Event]:
        """
        该函数的作用是用于整合处理 LLM 返回的格式化内容，对里面的 Thought, Action, Finish 进行解析，并返回事件对象 Event。这是 ReActSteamParser 类对外的唯一接口

        :param piece: chunk 文本增加
        :return: 对应的不同事件列表
        """
        self._buf += piece
        out: list[Event] = []

        while True:
            # 使用循环是可以直接对当前的 piece 找到对应的状态，至多 2 次循环
            if self._state == "seek":
                # 兜底：模型可能连 "Thought:" 都不写，直接输出 "Finish[答案]"。
                # 不处理的话，这段会被当成噪音丢掉，用户什么也看不到。
                fpos = self._find_finish()
                if fpos is not None:
                    self._buf = self._buf[fpos + len(self._FINISH):]
                    self._state = "answer"
                    continue

                # 兜底：模型可能写了 "Action:"，但这一行还没读完，
                # 缓冲区里暂时只有 "Action: Finish" 这种半截。
                # 这时候不能把它当成噪音丢掉，得留着等下一个分片。
                if self._buf.startswith(self._ACTION):
                    self._state = "action"
                    self._buf = self._buf[len(self._ACTION):]
                    continue

                # 后面应该是寻找 Thought:
                i = self._find_keyword()
                if i is None:
                    # 缓冲区尾部可能是 "Thought:" / "Action:" 的半个前缀
                    # （分片刚好切在关键字中间），必须留着等下一个分片。
                    keep = max(
                        self._keep_tail(self._buf, self._THOUGHT),
                        self._keep_tail(self._buf, self._ACTION),
                        self._keep_finish_tail(self._buf),
                    )
                    cut = len(self._buf) - keep
                    if cut > 0:
                        self._buf = self._buf[cut:]
                    break
                kw, pos = i
                self._state = "thought" if kw == self._THOUGHT else "action"
                self._buf = self._buf[pos + len(kw):]
                continue

            if self._state == "thought":
                # 兜底：模型有时不写 "Action:" 前缀，直接甩一个 "Finish[答案]" 出来。
                # 这种情况下如果不管，整段 "Finish[答案]" 会被当成思考内容原样显示，
                # 用户就会看到协议标记漏到了界面上。
                # 这里把裸 Finish 也识别成答案入口。
                fpos = self._find_finish()
                if fpos is not None:
                    self._record(out, "thought", self._buf[:fpos])
                    self._buf = self._buf[fpos + len(self._FINISH):]
                    self._state = "answer"
                    continue

                i = self._find_keyword()
                if i is None:
                    # 说明是没有找到符合标准的 Action: ，既有可能出现 chunk 分界的问题，需要截取安全字符
                    # （尾部可能是 "Thought:" / "Action:" 的半个前缀，要留着等下一个分片）
                    keep = max(
                        self._keep_tail(self._buf, self._ACTION),
                        self._keep_tail(self._buf, self._THOUGHT),
                        self._keep_finish_tail(self._buf),
                    )
                    cut = len(self._buf) - keep
                    if cut > 0:
                        self._record(out, "thought", self._buf[:cut])
                        self._buf = self._buf[cut:]
                    break

                kw, pos = i
                # 先把这一段思考吐出来
                self._record(out, "thought", self._buf[:pos])
                self._buf = self._buf[pos + len(kw):]
                # 关键：只有遇到 "Action:" 才切到 action 状态；
                # 遇到第二个 "Thought:" 仍然留在 thought 状态（模型经常会连着写好几段思考）
                self._state = "thought" if kw == self._THOUGHT else "action"
                continue

            if self._state == "action":
                # 找到 finish：Action: Finish[答案]
                # 这里允许裸 "Finish"（模型忘了写括号），
                # 因为 "Action:" 前缀已经被消费掉了，剩下的只能是协议标记。
                pos = self._find_finish(allow_bare=True)
                # finish 这个是由 finish[....]
                if pos is not None:
                    self._record(out, "finish", self._buf[:pos])
                    self._buf = self._buf[pos + len(self._FINISH):]
                    self._state = "answer"
                    continue

                if "\n" in self._buf:
                    # 普通调用工具函数
                    nl = self._buf.index("\n")
                    self._record(out, "action", self._buf[:nl])
                    self._buf = self._buf[nl:]
                    self._state = "done"
                    continue

                keep = self._keep_finish_tail(self._buf)
                cut = len(self._buf) - keep
                if cut > 0:
                    self._record(out, "action", self._buf[:cut]) # 一般来说这里不会有东西
                    self._buf = self._buf[cut:]
                break

            if self._state == "answer":
                # 处于回答状态, 要匹配第一个括号 [ / (
                if not self._bracket :
                    bi = -1
                    for cand in ["[", "("]:
                        p = self._buf.find(cand)
                        if p >= 0 and (bi < 0 or p < bi):
                            bi = p

                    if bi < 0:
                        if len(self._buf) > 32:
                            # 说明 LLM 返回的结果压根没有括号
                            self._record(out, "answer", self._buf)
                            self._buf = ""
                        break

                    self._bracket = self._buf[bi]
                    self._buf = self._buf[bi + 1:]
                    self._depth = 1
                    continue

                close = "]" if self._bracket == "[" else ")"
                buf, chunk, idx = self._buf, [], 0
                for idx,ch in enumerate(self._buf) :
                    if ch == self._bracket:
                        self._depth += 1
                    elif ch == close:
                        self._depth -= 1
                        if self._depth == 0:
                            self._state = "done"
                            break

                    chunk.append(ch)

                text = "".join(chunk)
                if text != "":
                    self._record(out, "answer", text)
                # 这里之所以要分开是为了保护最后一个字符是 "[" / "(", 如果全部匹配完了当然是指向下一个字符的
                self._buf = buf[idx+1 :]

                if self._state == "done":
                    continue

                break

            if self._state == "done":
                pass
            break
        return out

    def close(self):
        """流结束时冲刷残留缓冲。"""
        out: list[Event] = []
        if self._buf:
            kind = {"thought": "thought", "action": "action",
                    "answer": "answer"}.get(self._state, "raw")
            self._record(out, kind, self._buf)
            self._buf = ""
        return out

    def _record(self, out: list[Event], kind: str, text: str):
        """统一出口：既往事件流里塞，也把内容累积到实例属性上。

        业务层直接读 parser.thought / parser.action / parser.answer / parser.saw_finish，
        不用再拿同一份文本用正则重新解析一遍（以前是两套解析，容易对不上）。
        """
        if not text:
            return
        out.append((kind, text))
        if kind == "thought":
            self.thought += text
        elif kind == "action":
            self.action += text
        elif kind == "answer":
            self.answer += text
            self.saw_finish = True
        elif kind == "finish":
            self.saw_finish = True

    def _find_keyword(self) -> tuple[str, int] | None:
        """找到最早出现的 Thought: / Action: 。 因为会出现嵌套的情况 """
        best = None
        for kw in (self._THOUGHT, self._ACTION):
            p = self._buf.find(kw)
            if p >= 0 and (best is None or p < best[1]):
                best = (kw, p)

        return best

    def _find_finish(self, allow_bare: bool = False) -> int | None:
        """找到 "Finish" 协议标记的位置（找不到返回 None）。

        认成协议标记需要同时满足：
            1. "Finish" 出现在行首（前面只有空白）；
            2. 后面（允许有空格）是 "[" 或 "(" —— 这是最明确的情况，直接认。

        allow_bare=True 时，额外允许"裸 Finish"（后面什么都没有）：
            这种写法只有在**已经确定这一行就是 Action 行**时才安全
            （见 action 状态：那里 "Action:" 前缀已经被消费掉了，
            剩下的内容以 "Finish" 开头就一定是协议标记）。
            seek / thought 状态下不能用 —— 思考里可能有 "Finished"、
            "我要 Finish 一下" 这类自然语言，误判会把思考截断，
            甚至把后半截当成答案显示出来。

        为什么要求这么严：
            思考里完全可能出现 "我要 Finish 一下"、"Finished" 这类自然语言，
            那不是协议标记，不能当成答案入口 —— 否则思考会被截断，
            甚至把后半截当成答案显示出来。

        为什么允许 "Finish [答案]" 这种带空格的写法：
            模型的输出格式很不统一，实测见过 "Finish[答案]" 和 "Finish [答案]" 两种，
            都应该认。
        """
        for line_start in self._line_starts():
            rest = self._buf[line_start:]
            stripped = rest.lstrip()
            offset = len(rest) - len(stripped)
            if not stripped.startswith(self._FINISH):
                continue

            after = stripped[len(self._FINISH):]
            if after[:1] in ("[", "("):
                # 最明确的情况："Finish[答案]" / "Finish(答案)"
                return line_start + offset

            # "Finish [答案]"：括号前面可以有空格
            after_stripped = after.lstrip()
            if after_stripped[:1] in ("[", "("):
                return line_start + offset

            if allow_bare and after_stripped == "":
                # 裸 "Finish"：只有 action 状态才允许
                return line_start + offset

        return None

    def _line_starts(self) -> list[int]:
        """返回缓冲区里每一行的起始下标（含 0）。"""
        starts = [0]
        for idx, ch in enumerate(self._buf):
            if ch == "\n":
                starts.append(idx + 1)
        return starts

    @staticmethod
    def _keep_tail(buf: str, keyword: str) -> int:
        """返回 buf 尾部可能是 keyword 前缀的最长长度"""
        for i in range(min(len(buf), len(keyword) - 1), 0, -1):
            # 这里的减一，是因为本来这里就不是用来匹配整个字符的地方，这里的都是残缺的
            if buf.endswith(keyword[:i]):
                return i

        return 0

    def _keep_finish_tail(self, buf: str) -> int:
        """返回 buf 尾部"可能是协议标记开头"的最长长度（可能是 0，表示整个丢掉）。

        和 ``_keep_tail`` 的区别：
            ``_keep_tail(buf, "Finish")`` 找的是"结尾是某个前缀"的情况，
            最多保留 5 个字符（"Finis"），而且假设 keyword 后面一定还有别的字符。

        但协议标记 "Finish" 是**从行首开始**的：缓冲区里可能是
        "Fin" / "Finish" / "Finish " / "Finish [" 这些分片，
        它们全都应该原样留着，等下一个分片到达再判断。
        一旦看到 "Finish" 后面跟了非空白字符（比如 "ed"、"一下"），
        就说明这不是协议标记，可以放心丢掉。

        只在**行首**才保留：行中间的 "Finish" 是自然语言的一部分，
        不该被当成协议标记的苗头。
        """
        # 找到最后一行（最后一行是唯一还可能"未完成"的部分）
        line_start = buf.rfind("\n") + 1
        line = buf[line_start:]
        stripped = line.lstrip()
        if not stripped:
            return 0

        # 行首要么是 "Finish" 的**前缀**（"Fin" / "Fini" / "Finish"），
        # 要么就是 "Finish" 本身（后面可以跟空格 / 方括号 / 圆括号）。
        #
        # 注意方向：既要看 "行首是不是 Finish 的开头"，也要看
        # "行首已经完整写出了 Finish、后面还跟了什么"。
        # 少了后一半判断，"Finish "（带尾随空格）就会被当成
        # "不是 Finish 的前缀" 而整段丢掉 —— 于是 "Finish [答案]" 永远认不出来。
        if self._FINISH.startswith(stripped):
            # 还没写完（"Fin" / "Fini"）：留着等下一个分片
            return len(stripped)

        if not stripped.startswith(self._FINISH):
            return 0

        # "Finish" / "Finish " / "Finish [" —— 全部保留
        # 但如果 "Finish" 后面跟了别的非空白字符，说明不是协议标记
        after = stripped[len(self._FINISH):]
        if after and not after[:1].isspace() and after[:1] not in ("[", "("):
            return 0

        return len(stripped)

class ReActAgent(Agent):
    """
    **ReActAgent** 的核心是循环，不断地执行 “格式化提示词输入 -> 调用 LLM -> 调用 Tools -> 整合结果输出 ”。

    - 格式化提示词: 要求 system 的提示词要能够规范 LLM 的输出格式，以便更好地截取 answer. 同时也要提供历史的回答记录 assistant
    - 整合结果输出: 每个大模型的输出各不一样，有些具有 <think>...</think> 的输出，所以必须使用正则表达式
    -
    """

    _MAPPING = {
        "thought": (EventType.THOUGHT, "thought"),
        "action": (EventType.ACTION, "action"),
        "answer": (EventType.ANSWER, "answer"),
    }

    def __init__(self, client: LLM, max_steps: int = 5, max_retry_count: int = 3, history_turns: int = 10,
            event_sink: EventSink | None = None,
            long_term_memory: LongTermMemory | None = None):

        super().__init__(client, max_steps, max_retry_count, history_turns, event_sink,
                         long_term_memory=long_term_memory)

        # 历史渲染成文本后填进模板的 {history} 占位符（没历史就是空串）
        history_text = self._format_history(self._history)

        system_content = REACT_PROMPT_TEMPLATE.format(
            tools=tool_manager.to_json(),
            history=history_text,
        )

        self._context: Memory = Memory({
            "role": "system",
            "content": system_content
        }, 4096)

        # 已经固化过的流（stream_id 集合）。
        # 用来防止同一条流被固化两次 —— 重复固化会让 UI 多出一个空面板。
        self._finalized_streams: set[str] = set()


    async def run(self, question: str) -> str:
        """
        **ReActAgent** 真正地执行部分，用户输入一个 **question** 后，经过循环模型不断 Thought 和完善信息。
        :param question: 用户输入的一个简单的问题
        :return: **ReAct** 的综合结果
        """

        # 轮次计数：每问一次 +1。
        # turn_id 的语义是「用户发起的第几轮询问」——
        # 短期记忆按它把消息分轮，截断时**按轮**丢最老的（丢一轮 = 丢一整次问答），
        # 而不是按条丢（按条丢会把一轮问答劈成两半，模型看着莫名其妙）。
        self._turn_count += 1

        failure_count = 0 # 记录模型**连续**失败次数，防止一直无效调用

        # 每轮开始时清空「已固化流」记录：
        #   stream_id 里带 step（如 answer:1），而 step 每轮从 1 重新数 ——
        #   不清就会把上一轮的同名流当成「已固化」，导致本轮最终答案被吞掉；
        #   被 Ctrl-C 中断的那一轮也会留下残留。
        self._finalized_streams.clear()

        self._context.add_message({ "role": "user", "content": question },self._turn_count)

        self._notify(EventType.USER_INPUT, question)

        for i in range(self._max_steps):
            llm_output, parser = self._run_llm_turn(step=i + 1)

            if not llm_output:
                failure_count += 1
                if failure_count > self._max_retry_count:
                    self._notify(EventType.NOTICE, "LLM 失败次数过多，请重新询问")
                    return ""
                continue

            self._context.add_message({"role": "assistant", "content": llm_output},self._turn_count)

            # ① 模型给出了最终答案
            if parser.saw_finish:
                final_answer = parser.answer.strip() or self._parse_finish(llm_output)
                self._notify_final_answer(final_answer, step=i + 1)
                self._save_to_long_memory(question, final_answer)
                return final_answer


            action_text = parser.action.strip()

            # ② 没有 Action 行 —— 模型可能根本没走 ReAct，直接把答案说出来了。
            #    这种情况下不应该当成"格式错误"反复重试（那会把答案全丢掉）。
            if not action_text:
                plain_answer = self._extract_plain_answer(llm_output)
                if plain_answer:
                    # 模型没走 ReAct，这段文本在解析器里被当成"思考"了，
                    # 这里再按最终答案的格式输出一次，用户才能看到答案。
                    self._notify_final_answer(plain_answer, step=i + 1)
                    self._save_to_long_memory(question, plain_answer)
                    return plain_answer

                failure_count += 1
                if failure_count > self._max_retry_count:
                    self._notify(EventType.NOTICE, "[ LLM Thought Error ] 失败次数过多，请重新询问")
                    return ""

                self._context.add_message({"role": "user", "content": "Observation: ERROR 未能解析出有效的 Thought 或 Action, 请检查上一次 assistant 的 content"},self._turn_count)
                continue

            # ③ 执行 Action
            tool_name, tool_args = self._parse_action(action_text)
            if not tool_name:
                # ... 处理无效Action格式 ...
                self._context.add_message({"role": "user","content": "Observation: ERROR 未能在 Action 字段里面解析出有效的信息 tool_name(tool_input), 请检查上一次 assistant 的 content"},self._turn_count)
                failure_count += 1
                if failure_count > self._max_retry_count:
                    self._notify(EventType.NOTICE, "[ LLM Action Analyses Error ] 失败次数过多，请重新询问")
                    # 这里要 return 而不是 break：
                    # break 会掉到循环下面的「已达到最大步数，流程终止。」，
                    # 那句提示说的是步数不够，跟这里的真实原因（解析一直失败）完全不符，
                    # 用户会被误导成「模型不够聪明，问得不够多」。
                    return ""
                continue


            # ④ 调用真实工具（错误分类 + 裸字符串载荷兜底）
            started = time.perf_counter()
            error_kind: str | None = None
            error_message: str = ""
            try:
                payload = self._decode_tool_args(tool_name, tool_args)
                observation = await tool_manager.execute(tool_name, payload)
                # 成功执行了一次工具 → 失败计数清零
                # （以前是整场累计，等于整场只允许 3 次失误，哪怕中间成功过）
                failure_count = 0
            except ToolError as e:
                # 工具名错 / 参数不合法 / 工具自己挂了 —— 结构化回喂，模型才知道该改什么
                observation = json.dumps(
                    {"error": {"type": e.kind, "message": str(e)}}, ensure_ascii=False
                )
                error_kind = e.kind
                error_message = str(e)
                failure_count += 1
            except ValueError as e:
                # json.JSONDecodeError 也是 ValueError：载荷根本不是合法 JSON
                observation = json.dumps(
                    {"error": {"type": "invalid_arguments", "message": str(e)}}, ensure_ascii=False
                )
                error_kind = "invalid_arguments"
                error_message = str(e)
                failure_count += 1

            duration_ms = (time.perf_counter() - started) * 1000

            # 工具调用卡：先发「开始调用」，再发「结果」，UI 会用同一张卡刷新
            self._notify(
                EventType.TOOL_CALL, "", stream_id=f"tool:{tool_name}:{i}",
                tool_name=tool_name, arguments=tool_args,
            )
            self._notify(
                EventType.TOOL_RESULT, observation, stream_id=f"tool:{tool_name}:{i}",
                final=True,
                tool_name=tool_name,
                ok=error_kind is None,
                duration_ms=duration_ms,
                **({"error_kind": error_kind} if error_kind else {}),
            )

            # 工具失败时**额外**发一条 ERROR 事件。
            #
            # 为什么不能只靠工具卡：失败原因（"工具执行失败: LookupError: ..."）
            # 藏在 observation 这个 JSON 字符串里，用户不点开那张卡根本看不到，
            # 表现就是"终端一直不出东西、像是卡死了"。
            # 现在失败会有一条醒目的错误行，直接说明哪里出了问题。
            if error_kind is not None:
                self._notify(
                    EventType.ERROR,
                    f"工具 {tool_name} 调用失败：{error_message}",
                    error_kind=error_kind,
                    tool_name=tool_name,
                )

            # 将本轮的Action和Observation添加到历史记录中
            self._context.add_message({"role": "user","content": f"Observation: {observation}"},self._turn_count)

            if failure_count > self._max_retry_count:
                self._notify(EventType.NOTICE, "[ LLM Action Analyses Error ] 失败次数过多，请重新询问")
                return ""

        # 循环结束
        self._notify(EventType.NOTICE, "已达到最大步数，流程终止。")
        return ""

    # (这些方法是 ReActAgent 类的一部分)
    @staticmethod
    def _decode_tool_args(tool_name: str, raw_args: str) -> dict:
        """解码 Action 里的工具载荷。

        模型在 text 模式下的写法非常不统一，实测见过这几种：

            1. JSON 对象   → get_latitude_and_longitude[{"name": "Beijing"}]
            2. 裸字符串    → get_latitude_and_longitude[Beijing]
            3. key: value  → get_latitude_and_longitude[name: Beijing]      ← 最高频的错误写法
            4. 多参数      → get_weather[latitude: 39.9, longitude: 116.4]

        第 3 种以前会被当成"裸字符串"，于是 "name: Beijing" 整个塞进第一个必填参数，
        变成 {"name": "name: Beijing"}，工具查不到地点直接抛 LookupError。
        症状是模型反复重试、终端看着像卡死。

        所以这里按「宽容解析」的思路逐级降级：
        JSON → key:value 对 → 裸字符串。
        降级到裸字符串时依赖 ToolManager.get_arguments()，
        所以两者必须成对存在。
        """
        raw = (raw_args or "").strip()
        if not raw:
            raise ValueError("Action 参数为空")

        # ① JSON 对象
        if raw.startswith("{"):
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("Action 参数必须是 JSON 对象")
            return payload

        # ② 裸字符串（允许带引号）
        if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
            raw = json.loads(raw)

        # ③ key: value 形式（模型自己发明的语法）
        kv_payload = ReActAgent._parse_key_value_args(tool_name, raw)
        if kv_payload is not None:
            return kv_payload

        # ④ 裸字符串 → 第一个必填参数
        argument_schema = tool_manager.get_arguments(tool_name)
        if argument_schema is None:
            raise ValueError(f"未找到工具 '{tool_name}' 的参数定义")
        required = argument_schema.required_params
        if not required:
            raise ValueError(f"工具 '{tool_name}' 没有必填参数，无法接收裸字符串载荷")
        return {required[0]: raw}

    @staticmethod
    def _parse_key_value_args(tool_name: str, raw: str) -> dict | None:
        """解析 ``key: value, key2: value2`` 形式的 Action 参数。

        返回 None 表示「不像 key:value 形式」，交给调用方降级。

        只接受**该工具 schema 里真实存在的参数名** —— 否则 "Beijing: Shanghai"
        这种普通文本会被误判成 kv 对（它确实长得像）。

        值会按 schema 里的类型做转换：数字转 int/float，
        [a, b] 这种列表按 JSON 解析 —— 因为模型写 kv 形式时
        几乎不会给数组加引号（current: [temperature_2m]）。
        """
        argument_schema = tool_manager.get_arguments(tool_name)
        if argument_schema is None:
            return None

        # schema 里的合法参数名 + 每个参数的类型
        schema = argument_schema.model_json_schema()
        properties = schema.get("properties", {})
        known = set(properties.keys())

        # 逐个逗号切分，每段都必须是 "key: value"
        # 切分要**括号感知**：数组值里自带逗号
        # （latitude: [39.9, 31.2], longitude: [...]）
        pairs: dict[str, Any] = {}
        for segment in ReActAgent._split_kv_segments(raw):
            segment = segment.strip()
            if not segment:
                continue
            if ":" not in segment:
                return None
            key, _, value = segment.partition(":")
            key = key.strip()
            value = value.strip()
            if key not in known:
                # 不是已知参数 → 整段就不是 kv 形式
                return None
            pairs[key] = ReActAgent._coerce_arg_value(value, properties[key])

        return pairs or None

    @staticmethod
    def _split_kv_segments(raw: str) -> list[str]:
        """按逗号切分 kv 载荷，但**跳过方括号/大括号内部的逗号**。

        "latitude: [39.9, 31.2], longitude: [116.4, 121.5]"
        必须切成两段，而不是四段 —— 否则数组里的坐标会被当成新的 kv 对。
        """
        segments: list[str] = []
        depth = 0
        current: list[str] = []

        for char in raw:
            if char in "[{":
                depth += 1
            elif char in "]}":
                depth = max(0, depth - 1)

            if char == "," and depth == 0:
                segments.append("".join(current))
                current = []
                continue

            current.append(char)

        if current:
            segments.append("".join(current))
        return segments

    @staticmethod
    def _coerce_arg_value(value: str, prop_schema: dict[str, Any]) -> Any:
        """把 kv 形式里的字符串值转成 schema 声明的类型。

        模型写 kv 形式时不会关心类型：
            count: 5                      → 期望 integer
            latitude: 39.9                → 期望 number
            current: [temperature_2m]      → 期望 array
        不转的话 Arguments.validate() 会因为类型不符把工具调用打回，
        模型就会陷入"改一次错一次"的死循环。
        """
        # 去掉引号
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1]

        prop_type = prop_schema.get("type")

        # 数组：尽量按 JSON 解析；不是合法 JSON 就拆逗号
        if prop_type == "array":
            items_schema = prop_schema.get("items", {})
            item_type = items_schema.get("type")
            if value.startswith("["):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, list):
                    return parsed
            # 模型写 kv 时数组常常是标量："latitude: 39.9"
            # 按 schema 声明的元素类型转成单元素列表
            stripped = value.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                stripped = stripped[1:-1]
            items = [part.strip().strip('"\'') for part in stripped.split(",") if part.strip()]
            if item_type in ("integer", "number"):
                coerced = []
                for item in items:
                    try:
                        coerced.append(int(item) if item_type == "integer" else float(item))
                    except ValueError:
                        coerced.append(item)
                return coerced
            return items

        # 对象：只能是 JSON
        if prop_type == "object":
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value

        if prop_type == "integer":
            try:
                return int(value)
            except ValueError:
                return value

        if prop_type == "number":
            try:
                return float(value)
            except ValueError:
                return value

        if prop_type == "boolean":
            lowered = value.lower()
            if lowered in ("true", "false"):
                return lowered == "true"

        return value

    @staticmethod
    def _parse_action(action_text: str) -> tuple[str, str]:
        """解析Action字符串，提取工具名称和输入。

        收紧成"整串都要匹配"的正则：原来 r"(\\w+)\\[(.*)]" 只要开头像工具名就算成功，
        尾部多出来的垃圾会被当成工具入参传进去。
        """
        match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(.*)]\s*$", action_text, re.DOTALL)
        if match:
            return match.group(1), match.group(2)
        return "", ""

    @staticmethod
    def _extract_plain_answer(text: str) -> str:
        """模型没有给出 Action，但可能直接把答案说出来了。

        去掉 "Thought:" 开头的思考行，剩下的就是答案；
        如果去掉之后什么都不剩，说明模型只是干想没作答 —— 返回 "" 让上层按格式错误处理。

        还要剥掉残留的 "Finish[...]" 包装：
            用户的要求是「回答里不要出现 Finish 标记」。
            协议层已经处理掉了标准路径，但模型偶尔会写出
            "我的答案是：Finish[xxx]" 这种半吊子格式，
            这里统一把括号里的内容提出来，保证界面上是干净的答案。
        """
        lines = [line.strip() for line in text.splitlines()]
        kept = [line for line in lines if line and not line.startswith("Thought:")]
        joined = "\n".join(kept).strip()

        # 剥掉 "Finish[...]" / "Finish(...)" 包装（可能不止一处）
        pattern = re.compile(r"Finish\s*[\[(]\s*(?P<ans>.*?)\s*[])]", re.DOTALL)
        while True:
            match = pattern.search(joined)
            if not match:
                break
            joined = (joined[: match.start()] + match.group("ans") + joined[match.end():]).strip()

        return joined

    @staticmethod
    def _parse_finish(text: str) -> str:
        """从文本里提取 Finish[...] 中的最终答案，兼容 Finish[xxx] / Finish(xxx)。"""
        match = re.search(r"Finish\s*[\[(]\s*(?P<ans>.*?)\s*[])]", text, re.DOTALL)
        if match:
            return match.group("ans")
        # 兜底：模型忘了收尾括号
        match = re.search(r"Finish\s*[\[(]\s*(?P<ans>.*)$", text, re.DOTALL)
        if match:
            return match.group("ans").strip()
        return ""


    def _run_llm_turn(self, step: int = 1) -> tuple[str, ReActSteamParser]:
        """跑一轮 LLM：把 thought / action / answer 分道输出。

        返回 (原始文本, 解析器)。业务判断直接读解析器累积出来的字段，
        不用再拿同一份文本用正则重新解析一遍（以前是两套解析，容易对不上）。

        输出方式：解析器每吐一段内容就发一个**流式事件**（带 stream_id），
        UI 层据此把同一段内容原地刷新，而不是刷出一堆重复行。
        """
        parser = ReActSteamParser()
        pieces: list[str] = []
        # 本轮出现过的流式段落（kind -> 累积文本）
        segments: dict[str, str] = {}

        def _on_retry() -> None:
            """LLM 要重试了：把上一次尝试吐出来的内容整体作废。

            三件事，缺一不可：
                1. 清掉已经收集的分片 —— 否则两次尝试的内容会拼在一起；
                2. 换一个新的解析器 —— 旧解析器里可能已经攒下了半句 thought / action，
                   接着用会把两个版本的半句话缝在一起；
                3. 通知 UI 丢弃对应的活动块 —— 屏幕上不能留着失败尝试的半截内容。
            """
            nonlocal parser
            pieces.clear()
            segments.clear()
            parser = ReActSteamParser()
            for kind in ("thought", "action", "answer"):
                self._notify(
                    EventType.STREAM_RESET, "",
                    stream_id=f"{kind}:{step}", step=step,
                )

        for piece in self._llm.think_stream(self._context.context,temperature=0.5,tools_call_option=False,
                on_retry=_on_retry):
            pieces.append(piece)
            for kind, text in parser.feed(piece):
                segments[kind] = segments.get(kind, "") + text
                self._emit(kind, text, step)

        for kind, text in parser.close():
            segments[kind] = segments.get(kind, "") + text
            self._emit(kind, text, step)

        # 本轮结束 → 固化这一轮的各个段落。
        #
        # 为什么到这里才固化：解析器吐出来的 thought / action / answer
        # 全都是**增量片段**（比如 "Thought: 让我" + "分片思考" + "一下\n"
        # 是三片，拼起来才是一句完整的思考）。逐片固化会把一句话拆成好几行。
        # 只有当这一轮确实说完了，才知道这段内容不会再增长。
        for kind, text in segments.items():
            self._emit(kind, text, step, final=True)
            self._finalized_streams.add(f"{kind}:{step}")

        self._last_parser = parser
        return "".join(pieces), parser

    def _notify_final_answer(self, answer: str, *, step: int) -> None:
        """通知「最终答案已确定」。

        为什么要单独一个方法：
            答案在流式解析阶段可能已经作为 ANSWER 分片发出去了
            （stream_id = f"answer:{step}"）。这里再发一次时，
            必须复用同一个 stream_id —— 否则 UI 会当成新内容，
            屏幕上就出现两个一模一样的答案面板。

            如果本轮压根没有流式发出过答案（比如模型没走 ReAct，
            答案是从纯文本里兜底提取的），那就新建一个流。

        为什么要判断「是不是已经固化过」：
            _run_llm_turn 在本轮结束时已经把 answer 段落固化过一次了
            （见那里的 segments 逻辑）。那时候答案块已经被 UI 提交并移出活动区，
            再发一次 final 事件只会新建一个空块 → 又多一个 Agent 面板。
        """
        stream_id = f"answer:{step}"
        if stream_id in self._finalized_streams:
            # 这条流已经固化过了 —— 不能再发，否则 UI 会多出一个面板。
            return
        self._finalized_streams.add(stream_id)
        self._notify(
            EventType.ANSWER, answer,
            stream_id=stream_id,
            final=True,
        )

    def _emit(self, kind: str, text: str, step: int = 1, *, final: bool = False) -> None:
        """把解析器事件翻译成 UI 事件。

        kind 是协议层的名字（thought / action / answer），
        这里映射到契约层的 EventType，并附带 stream_id 做流式归并。

        final=True 表示「这一段到此结束」—— UI 会把它固化成历史内容，
        而不是继续留在原地刷新。
        """

        target = self._MAPPING.get(kind)
        if target is None:
            return
        event_type, stream_key = target

        # stream_id 里带上 step：不同轮次复用同名 stream 会串到一块儿
        stream_id = f"{stream_key}:{step}"
        self._notify(
            event_type, text,
            stream_id=stream_id,
            step=step,
            final=final,
        )



REACT_PROMPT_TEMPLATE = """
你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应:
1. Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
2. Action: 你决定采取的行动，必须是以下格式之一:
- tool_name[tool_input]:调用一个可用工具。tool_input 必须是一个 **JSON 字符串**，格式为 {{"参数名": "参数值"}}，必须满足传递过去的约束。
- Finish[xxx] 当你认为已经获得最终答案时。
- 当你收集到足够的信息，能够回答用户的最终问题时，你必须在Action:字段后使用 Finish[最终答案] 来输出最终答案。不要重复输出

**tool_input 必须写成 JSON 对象，不要用 key: value 的简写形式。**
正确: get_latitude_and_longitude[{{"name": "Beijing"}}]
错误: get_latitude_and_longitude[name: Beijing]
错误: get_latitude_and_longitude[Beijing]
当参数是数组时也要写成 JSON 数组:
正确: get_weather[{{"latitude": [39.9], "longitude": [116.4], "current": ["temperature_2m"]}}]

3. 回答使用中文
4. 不要使用md格式回复

以前的对话信息:
{history}

"""

# ---------------------------------------------------------------------------
# 交互式入口已迁移到 src/cli/react_app.py（组合根）。
# 这里不再保留 __main__ 循环 —— 展示层和业务层要分开，
# 交互循环只应该在 CLI 层维护一份（src/cli/app.py 提供通用实现）。
# 运行方式：python -m src.cli.react_app
# ---------------------------------------------------------------------------
