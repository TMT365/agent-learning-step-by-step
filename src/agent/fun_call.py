"""
function call mode
run command:
    python -m src.agent.fun_call
"""
from src.llm import LLM
from src.function_call.tool import tool_manager, ToolError
from prompt_toolkit import prompt
from .base import Agent
from src.memory import ShortTermMemory
from typing import Any
import json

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

class FunctionCall(Agent):
    """
    FunctionCall class, inherits from Agent.
    """
    def __init__(self, llm: LLM, max_steps: int = 5, max_retry_count: int = 3,history_turns: int = 10):
        super().__init__(llm,max_steps,max_retry_count,history_turns)
        # 获取历史会话 dict 对象
        history_memory = self._format_history(self._history)
        # 初始化该类的系统提示词
        system_memory = SYSTEM_PROMPT.format(history_memory = history_memory or "无历史对话")
        # 给记忆里面注入新的提示词
        self._long_memory.context[0] = {"role": "system", "content": system_memory}
        self._context = ShortTermMemory({
            "role": "system",
            "content": system_memory
        },4096)

    def run(self, question: str) -> str:
        """
        分流式和非流式解析 function call 的 response
        """
        failure_count = 0 # 记录模型连续失败的次数，防止模型一直无效调用
        self._context.add_message({"role" : "user", "content" : question})

        for i in range(self._max_steps): # 控制一个问题 LLM 不能超过这个步数的调用
            # 调用 LLM 的 think_stream
            llm_output = self._run_llm_turn()

            if not llm_output and not self._llm.tools_call:
                failure_count += 1
                if failure_count > self._max_retry_count:
                    print("\n[ LLM Action Analyses Error ] 失败次数过多，请重新询问")
                    break
                continue

            tools_call = self._llm.tools_call

            if tools_call:
                self._context.add_message({"role" : "assistant", "content": "", "tool_calls": tools_call})
                # list
                for call in tools_call:
                    # 调用工具获取返回结果
                    function_name = call["function"]["name"]
                    args = call["function"]["arguments"]
                    func_id = call["id"]

                    # 统一出口：成功 → 工具结果 JSON；失败 → 结构化 error JSON
                    answer, ok = self._invoke_tool(function_name, args)

                    if ok:
                        failure_count = 0
                    else:
                        failure_count += 1

                    print(f"\n调用结果: \n{answer}")
                    # answer 本身就是 JSON 文本，**不能再 dumps 一次**，
                    # 否则模型收到的是「JSON 的 JSON」（双重编码）。
                    self._context.add_message({"role": "tool", "tool_call_id": func_id, "content": answer})

                print("\n本次所有工具执行完毕")

                if failure_count > self._max_retry_count:
                    print("\n[ LLM Action Analyses Error ] 失败次数过多，请重新询问")
                    break

            if llm_output and not self._llm.tools_call:
                self._context.add_message({"role" : "assistant", "content" : llm_output})
                self._save_to_long_memory(question, llm_output)
                return llm_output

        # 循环结束
        print("已达到最大步数，流程终止。")
        return ""

    def _invoke_tool(self, function_name: str, raw_args: Any) -> tuple[str, bool]:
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
            return tool_manager.execute(function_name, payload), True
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

    def _run_llm_turn(self) -> str :
        """
        这里对模型的 think_stream 结果进行整理输出，输出 llm_output
        """
        pieces: list[str] = []

        for piece in self._llm.think_stream(self._context.context):
            pieces.append(piece)
            print(piece,end="")

        print()
        return "".join(pieces).strip()


if __name__ == "__main__":
    try:

        llm_client = LLM()
        agent = FunctionCall(llm_client, 15)

        # print(tool_manager.to_json())

        print("--- 调用LLM ---")

        # 多轮对话
        while 1:
            # 原生的input()是默认以字节流输入的，对于中文这种多字节的编码，在删除时必须按2次backspace，使用这个工具可以完美避免
            user_input = prompt("请输入本次对话内容：(输入 q 退出)：").strip()

            if user_input.lower() in ["exit", "quit","q"]:
                print("GoodBye!")
                break

            if user_input.lower() == "clear":
                agent.clear()
                continue

            agent.run(user_input)

    except Exception as e:
        print(e)