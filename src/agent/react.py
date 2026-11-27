"""
古法模拟 Agent 的 ReAct 模式和多轮对话后的记忆存储，暂时不使用 langchain. Thought -> Action -> Observation
智能体将不断重复这个 Thought -> Action -> Observation 的循环，将新的观察结果追加到历史记录中，形成一个不断增长的上下文，直到它在Thought中认为已经找到了最终答案，然后输出结果。这个过程形成了一个强大的协同效应：推理使得行动更具目的性，而行动则为推理提供了事实依据。
"""

# python -m src.agent.react
import re, json
from prompt_toolkit import prompt
from src.memory import ShortTermMemory
from src.function_call.tool import tool_manager, ToolError
from src.llm import LLM
from .base import Agent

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
                # 后面应该是寻找 Thought:
                i = self._find_keyword()
                if i is None:
                    keep = self._keep_tail(self._buf, self._THOUGHT)
                    cut = len(self._buf) - keep
                    if cut > 0:
                        self._buf = self._buf[cut:]
                    break
                kw, pos = i
                self._state = "thought" if kw == self._THOUGHT else "action"
                self._buf = self._buf[pos + len(kw):]
                continue

            if self._state == "thought":
                i = self._find_keyword()
                if i is None:
                    # 说明是没有找到符合标准的 Action: ，既有可能出现 chunk 分界的问题，需要截取安全字符
                    keep = self._keep_tail(self._buf, self._ACTION)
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
                # 找到 finish
                pos = self._buf.find(self._FINISH)
                nl = self._buf.find("\n")
                # finish 这个是由 finish[....]
                if pos >= 0 and (nl < 0 or pos < nl) and not self._buf[:pos].strip():
                    self._record(out, "finish", self._buf[:pos])
                    self._buf = self._buf[pos + len(self._FINISH):]
                    self._state = "answer"
                    continue

                if nl >= 0:
                    # 普通调用工具函数
                    self._record(out, "action", self._buf[:nl])
                    self._buf = self._buf[nl:]
                    self._state = "done"
                    continue

                keep = self._keep_tail(self._buf, self._FINISH)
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

    @staticmethod
    def _keep_tail(buf: str, keyword: str) -> int:
        """返回 buf 尾部可能是 keyword 前缀的最长长度"""
        for i in range(min(len(buf), len(keyword) - 1), 0, -1):
            # 这里的减一，是因为本来这里就不是用来匹配整个字符的地方，这里的都是残缺的
            if buf.endswith(keyword[:i]):
                return i

        return 0

class ReActAgent(Agent):
    """
    **ReActAgent** 的核心是循环，不断地执行 “格式化提示词输入 -> 调用 LLM -> 调用 Tools -> 整合结果输出 ”。

    - 格式化提示词: 要求 system 的提示词要能够规范 LLM 的输出格式，以便更好地截取 answer. 同时也要提供历史的回答记录 assistant
    - 整合结果输出: 每个大模型的输出各不一样，有些具有 <think>...</think> 的输出，所以必须使用正则表达式
    -
    """

    def __init__(self, client: LLM, max_steps: int = 5,max_retry_count: int = 3, history_turns: int = 10):

        super().__init__(client,max_steps,max_retry_count,history_turns)

        # 历史渲染成文本后填进模板的 {history} 占位符（没历史就是空串）
        history_text = self._format_history(self._history)

        system_content = REACT_PROMPT_TEMPLATE.format(
            tools=tool_manager.to_json(),
            history=history_text,
        )

        self._long_memory.context[0] = {"role": "system", "content": system_content}

        self._context: ShortTermMemory = ShortTermMemory({
            "role": "system",
            "content": system_content
        }, 4096)


    def run(self, question: str) -> str:
        """
        **ReActAgent** 真正地执行部分，用户输入一个 **question** 后，经过循环模型不断 Thought 和完善信息。
        :param question: 用户输入的一个简单的问题
        :return: **ReAct** 的综合结果
        """

        failure_count = 0 # 记录模型**连续**失败次数，防止一直无效调用

        self._context.add_message({ "role": "user", "content": question })

        for i in range(self._max_steps):
            llm_output, parser = self._run_llm_turn()

            if not llm_output:
                failure_count += 1
                if failure_count > self._max_retry_count:
                    print("\n LLM 失败次数过多，请重新询问")
                    break
                continue

            self._context.add_message({"role": "assistant", "content": llm_output})

            # ① 模型给出了最终答案
            if parser.saw_finish:
                final_answer = parser.answer.strip() or self._parse_finish(llm_output)
                print()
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
                    self._emit("answer", plain_answer, [0, 0, 0])
                    print()
                    self._save_to_long_memory(question, plain_answer)
                    return plain_answer

                failure_count += 1
                if failure_count > self._max_retry_count:
                    print("\n[ LLM Thought Error ] 失败次数过多，请重新询问")
                    break

                self._context.add_message({"role": "user", "content": "Observation: ERROR 未能解析出有效的 Thought 或 Action, 请检查上一次 assistant 的 content"})
                continue

            # ③ 执行 Action
            tool_name, tool_args = self._parse_action(action_text)
            if not tool_name:
                # ... 处理无效Action格式 ...
                self._context.add_message({"role": "user","content": "Observation: ERROR 未能在 Action 字段里面解析出有效的信息 tool_name(tool_input), 请检查上一次 assistant 的 content"})
                failure_count += 1
                if failure_count > self._max_retry_count:
                    print("\n[ LLM Action Analyses Error ] 失败次数过多，请重新询问")
                    break
                continue


            # ④ 调用真实工具（错误分类 + 裸字符串载荷兜底）
            try:
                payload = self._decode_tool_args(tool_name, tool_args)
                observation = tool_manager.execute(tool_name, payload)
                # 成功执行了一次工具 → 失败计数清零
                # （以前是整场累计，等于整场只允许 3 次失误，哪怕中间成功过）
                failure_count = 0
            except ToolError as e:
                # 工具名错 / 参数不合法 / 工具自己挂了 —— 结构化回喂，模型才知道该改什么
                observation = json.dumps(
                    {"error": {"type": e.kind, "message": str(e)}}, ensure_ascii=False
                )
                failure_count += 1
            except ValueError as e:
                # json.JSONDecodeError 也是 ValueError：载荷根本不是合法 JSON
                observation = json.dumps(
                    {"error": {"type": "invalid_arguments", "message": str(e)}}, ensure_ascii=False
                )
                failure_count += 1

            print(f"\n调用结果: \n{observation}")

            # 将本轮的Action和Observation添加到历史记录中
            self._context.add_message({"role": "user","content": f"Observation: {observation}"})

            if failure_count > self._max_retry_count:
                print("\n[ LLM Action Analyses Error ] 失败次数过多，请重新询问")
                break

        # 循环结束
        print("已达到最大步数，流程终止。")
        return ""

    # (这些方法是 ReActAgent 类的一部分)
    @staticmethod
    def _decode_tool_args(tool_name: str, raw_args: str) -> dict:
        """解码 Action 里的工具载荷。

        两种形态：
          1. JSON 对象   → 直接 json.loads
          2. 裸字符串    → 映射到该工具的**第一个必填参数**
             （text 模式下模型经常写成 get_weather[Beijing]，
               以前这里直接 json.loads 会炸，整轮对话直接崩掉）

        第 2 种依赖 ToolManager.get_arguments()，所以两者必须成对存在。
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

        # ③ 裸字符串 → 第一个必填参数
        argument_schema = tool_manager.get_arguments(tool_name)
        if argument_schema is None:
            raise ValueError(f"未找到工具 '{tool_name}' 的参数定义")
        required = argument_schema.required_params
        if not required:
            raise ValueError(f"工具 '{tool_name}' 没有必填参数，无法接收裸字符串载荷")
        return {required[0]: raw}

    @staticmethod
    def _parse_action(action_text: str) -> tuple[str, str]:
        """解析Action字符串，提取工具名称和输入。

        收紧成"整串都要匹配"的正则：原来 r"(\\w+)\\[(.*)]" 只要开头像工具名就算成功，
        尾部多出来的垃圾会被当成工具入参传进去。
        """
        match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(.*)\]\s*$", action_text, re.DOTALL)
        if match:
            return match.group(1), match.group(2)
        return "", ""

    @staticmethod
    def _extract_plain_answer(text: str) -> str:
        """模型没有给出 Action，但可能直接把答案说出来了。

        去掉 "Thought:" 开头的思考行，剩下的就是答案；
        如果去掉之后什么都不剩，说明模型只是干想没作答 —— 返回 "" 让上层按格式错误处理。
        """
        lines = [line.strip() for line in text.splitlines()]
        kept = [line for line in lines if line and not line.startswith("Thought:")]
        return "\n".join(kept).strip()

    @staticmethod
    def _parse_finish(text: str) -> str:
        """从文本里提取 Finish[...] 中的最终答案，兼容 Finish[xxx] / Finish(xxx)。"""
        match = re.search(r"Finish\s*[\[(]\s*(?P<ans>.*?)\s*[\])]", text, re.DOTALL)
        if match:
            return match.group("ans")
        # 兜底：模型忘了收尾括号
        match = re.search(r"Finish\s*[\[(]\s*(?P<ans>.*)$", text, re.DOTALL)
        if match:
            return match.group("ans").strip()
        return ""


    def _run_llm_turn(self) -> tuple[str, ReActSteamParser]:
        """跑一轮 LLM：把 thought / action / answer 分道输出。

        返回 (原始文本, 解析器)。业务判断直接读解析器累积出来的字段，
        不用再拿同一份文本用正则重新解析一遍（以前是两套解析，容易对不上）。
        """
        parser = ReActSteamParser()
        pieces: list[str] = []
        has_print = [0,0,0]
        for piece in self._llm.think_stream(self._context.context):
            pieces.append(piece)
            for kind, text in parser.feed(piece):
                self._emit(kind, text, has_print)

        for kind, text in parser.close():
            self._emit(kind, text,has_print)


        self._last_parser = parser
        return "".join(pieces), parser

    @staticmethod
    def _emit(kind: str, text: str, has_print: list[int]) -> None:
        if kind == "thought":
            if has_print[0]:
                print(text, end="", flush=True)
            else:
                print(f"\n思考: {text}", end="", flush=True)  # 调试通道
                has_print[0] = 1
        elif kind == "action":
            if has_print[1]:
                print(text, end="", flush=True)
            else:
                print(f"\n🎬 行动: {text}", end="", flush=True)  # 调试通道
                has_print[1] = 1
        elif kind == "answer":
            if has_print[2]:
                print(text, end="", flush=True)
            else:
                print(f"\nfinal_answer: {text}", end="", flush=True)  # ★ 用户可见的流式答案
                has_print[2] = 1



REACT_PROMPT_TEMPLATE = """
你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应:
1. Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
2. Action: 你决定采取的行动，必须是以下格式之一:
- tool_name[tool_input]:调用一个可用工具。tool_input 必须是一个json类型的对象，必须满足传递过去的约束
- Finish[xxx] 当你认为已经获得最终答案时。
- 当你收集到足够的信息，能够回答用户的最终问题时，你必须在Action:字段后使用 Finish[最终答案] 来输出最终答案。不要重复输出

3. 回答使用中文
4. 不要使用md格式回复

以前的对话信息:
{history}

"""


if __name__ == "__main__":

    try:

        llm_client = LLM()
        react_agent = ReActAgent(llm_client, 15)

        print("--- 调用LLM ---")

        # 多轮对话
        while 1:
            # 原生的input()是默认以字节流输入的，对于中文这种多字节的编码，在删除时必须按2次backspace，使用这个工具可以完美避免
            user_input = prompt("请输入本次对话内容：(输入 q 退出)：").strip()

            if user_input.lower() in ["exit", "quit","q"]:
                print("GoodBye!")
                break

            if user_input.lower() == "clear":
                react_agent.clear()
                continue

            react_agent.run(user_input)

    except Exception as e:
        print(e)

'''
from getpass import getpass

api_key = getpass("请输入你的 API Key (输入时不可见): ")
print(f"你输入的 key 前四位是: {api_key[:4]}...")
'''