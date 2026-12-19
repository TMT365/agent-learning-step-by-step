"""
function call mode
run command:
    python -m src.cli.fun_call_app
"""
from src.core.events import (
    EventType,
)
from src.llm import LLM
from src.tools.tool import tool_manager, ToolError
from .base import Agent, EventSink
from src.memory import Memory
from typing import Any
import json
import time

SYSTEM_PROMPT = """
你是一个能力出众的 AI 助手。你可以通过调用提供的工具（Tools）来协助用户解决问题。

# 历史记忆
以下是用户与你在之前对话中的历史记录（可能为空）：
<history>
{history_memory}
</history>
请结合上述历史上下文来理解用户当前的意图。

# 工作原则
1. **按需调用工具**：当且仅当用户的问题需要执行特定操作、查询实时信息、或使用外部能力时，才调用相应的工具。日常对话请直接回答。
2. **参数严格对齐**：调用工具时，必须严格按照 Tool Schema 中定义的参数格式提供 JSON 参数，不要臆造不存在的参数。
3. **禁止假装执行**：绝对不要假装你已经调用了工具或伪造工具返回的结果。如果工具调用失败，请如实告知用户。
4. **注意工具依赖**：如果你不知道某个地点的经纬度，请先调用经纬度查询工具，获得坐标后再调用天气查询工具。绝不要自己编造坐标。
5. **并发控制**：如果用户要求查询多个独立的地点，你可以同时发起多个查询请求；但如果是同一个地点的关联查询，请遵循先后顺序。

# 输出要求
- 保持回答简明扼要、专业且礼貌。
- 如果你调用了工具，请根据工具返回的结果，为用户提炼出最终答案。
- 返回内容为纯文本中文，不要使用 Markdown 格式（如加粗 **、标题 # 等），直接输出自然语言。
"""

def _extract_error_kind(answer: str) -> str | None:
    """从工具结果 JSON 里抠出错误类型（没有错误就返回 None）。"""
    try:
        payload = json.loads(answer)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None
    kind = error.get("type")
    return str(kind) if kind else None

class FunctionCall(Agent):
    """
    FunctionCall class, inherits from Agent.
    """
    def __init__(self, llm: LLM, max_steps: int = 5, max_retry_count: int = 3,history_turns: int = 10,event_sink: EventSink | None = None):
        super().__init__(llm,max_steps,max_retry_count,history_turns,event_sink)
        # 获取历史会话 dict 对象
        history_memory = self._format_history(self._history)
        # 初始化该类的系统提示词
        system_memory = SYSTEM_PROMPT.format(history_memory = history_memory or "无历史对话")
        self._context = Memory({
            "role": "system",
            "content": system_memory
        },4096)

    async def run(self, question: str) -> str:
        """
        分流式和非流式解析 function call 的 response
        """

        # 轮次计数：每问一次 +1。
        # turn_id 的语义是「用户发起的第几轮询问」——
        # 短期记忆按它把消息分轮，截断时**按轮**丢最老的。
        self._turn_count += 1

        failure_count = 0 # 记录模型连续失败的次数，防止模型一直无效调用
        self._context.add_message({"role" : "user", "content" : question}, self._turn_count)

        self._notify(EventType.USER_INPUT, question)

        for i in range(self._max_steps): # 控制一个问题 LLM 不能超过这个步数的调用
            # 调用 LLM 的 think_stream
            llm_output = self._run_llm_turn(step=i + 1)

            if not llm_output and not self._llm.tools_call:
                failure_count += 1
                if failure_count > self._max_retry_count:
                    self._notify(EventType.NOTICE, "[ LLM Action Analyses Error ] 失败次数过多，请重新询问")
                    return ""

                continue

            tools_call = self._llm.tools_call

            if tools_call:
                self._context.add_message({"role" : "assistant", "content": "", "tool_calls": tools_call},self._turn_count) #type:ignore
                # list
                for call in tools_call:
                    # 调用工具获取返回结果
                    function_name = call["function"]["name"]
                    args = call["function"]["arguments"]
                    func_id = call["id"]

                    # 统一出口：成功 → 工具结果 JSON；失败 → 结构化 error JSON
                    started = time.perf_counter()
                    answer, ok =  await FunctionCall._invoke_tool(function_name, args)
                    duration_ms = (time.perf_counter() - started) * 1000

                    if ok:
                        failure_count = 0
                    else:
                        failure_count += 1

                    # 工具调用卡：先发「开始调用」，再发「结果」，UI 用同一张卡刷新
                    stream_id = f"tool:{function_name}:{i}"
                    self._notify(
                        EventType.TOOL_CALL, "", stream_id=stream_id,
                        tool_name=function_name, arguments=args,
                    )
                    error_kind = _extract_error_kind(answer)
                    self._notify(
                        EventType.TOOL_RESULT, answer, stream_id=stream_id, final=True,
                        tool_name=function_name, ok=ok, duration_ms=duration_ms,
                        **({"error_kind": error_kind} if error_kind else {}),
                    )

                    # answer 本身就是 JSON 文本，**不能再 dumps 一次**，
                    # 否则模型收到的是「JSON 的 JSON」（双重编码）。
                    self._context.add_message({"role": "tool", "tool_call_id": func_id, "content": answer},self._turn_count)

                self._notify(EventType.NOTICE, "本次所有工具执行完毕")

                if failure_count > self._max_retry_count:
                    self._notify(EventType.NOTICE, "[ LLM Action Analyses Error ] 失败次数过多，请重新询问")
                    return ""

            if llm_output and not self._llm.tools_call:
                self._context.add_message({"role" : "assistant", "content" : llm_output},self._turn_count)
                # 终结这条流式答案：复用同一个 stream_id，UI 才能把它固化成一块，
                # 而不是把已经显示过的内容再追加一遍。
                self._notify(
                    EventType.ANSWER, llm_output,
                    stream_id=f"answer:{i + 1}", final=True,
                )
                self._save_to_long_memory(question, llm_output)
                return llm_output

        # 在没有发生一直错误的前提下会到达这里，发生错误的退出已经使用 return 替换 break
        self._notify(EventType.NOTICE, "已达到最大步数，流程终止。")
        return ""

    @staticmethod
    async def _invoke_tool(function_name: str, raw_args: Any) -> tuple[str, bool]:
        """调用一个工具，返回 (回喂给模型的 JSON 文本, 是否成功)。

        错误分类（决定模型下一次该改什么）：
            - invalid_json          → 模型给的 arguments 不是合法 JSON
            - tool_not_found       → 模型写了不存在的工具名
            - invalid_arguments    → 模型参数没通过 schema 校验
            - tool_execution_failed→ 工具/网络自己挂了
            - unexpected_error     → 其余未预期异常
        """
        try:
            payload = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as e:
            return json.dumps(
                {"error": {"type": "invalid_json", "message": f"工具参数不是合法 JSON: {e}"}},
                ensure_ascii=False,
            ), False

        try:
            return await tool_manager.execute(function_name, payload), True
        except ToolError as e:
            return json.dumps(
                {"error": {"type": e.kind, "message": str(e)}},
                ensure_ascii=False,
            ), False
        except Exception as e:
            return json.dumps(
                {"error": {"type": "unexpected_error", "message": f"{type(e).__name__}: {e}"}},
                ensure_ascii=False,
            ), False

    def _run_llm_turn(self, step: int = 1) -> str :
        """
        这里对模型的 think_stream 结果进行整理输出，输出 llm_output

        输出改成流式事件：每收到一片就发一个带 stream_id 的事件，
        UI 层把同一 stream_id 的分片归并到一块原地刷新。
        """
        pieces: list[str] = []
        stream_id = f"answer:{step}"

        def _on_retry() -> None:
            """LLM 要重试了：把上一次尝试吐出来的内容整体作废。

            清掉已经收集的分片（否则两次尝试的内容会拼在一起），
            再通知 UI 把这条流的活动块丢掉（屏幕上不留失败尝试的半截内容）。
            """
            pieces.clear()
            self._notify(EventType.STREAM_RESET, "", stream_id=stream_id, step=step)

        for piece in self._llm.think_stream(self._context.context,temperature=0.5,tools_call_option=True,
                on_retry=_on_retry):
            pieces.append(piece)
            self._notify(EventType.ANSWER, piece, stream_id=stream_id, step=step)

        return "".join(pieces).strip()


# ---------------------------------------------------------------------------
# 交互式入口已迁移到 src/cli/fun_call_app.py（组合根）。
# 交互循环只在 CLI 层维护一份（src/cli/app.py 提供通用实现），
# 业务层不负责终端交互 —— 这样 agent 才能当普通库被复用。
# 运行方式：python -m src.cli.fun_call_app
# ---------------------------------------------------------------------------