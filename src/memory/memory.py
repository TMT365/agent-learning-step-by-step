"""
**memory** 这是我自定义 Agent 记忆存储的基类，目前有2个子类。
Update: 将原来的 [{"role":"...","content":"..."},...]扁平式存储信息变成
    [
        {
            "turn_id" : 1,
            "tokens" : ...,
            "message" : [
                {
                    "role": "user",
                    "content": ""
                },
                {
                    "role": "assistant",
                    "content": ""
                },
                {
                    "role": "tool",
                    "content": "",
                    "tool_call_id": ""
                }
            ]
        },
        ...,
    ]
"""
from openai.types.chat import ChatCompletionSystemMessageParam,ChatCompletionMessageParam
import tiktoken

class Memory:

    _RATE = 0.7

    def __init__(self, system_prompts: ChatCompletionSystemMessageParam ,capacity):

        # 只维护这一个字典
        self._context_dict: dict[int, dict] = {
            0: {"turn_id": 0, "tokens": 0, "message": [system_prompts]}
        }
        self._max_capacity = capacity
        # 1. 初始化编码器 (假设你用 gpt-4o，它会自动选 o200k_base)
        # 如果你不知道模型名，可以用 tiktoken.get_encoding("cl100k_base")
        self._encoder = tiktoken.encoding_for_model("gpt-4o")
        # 2. 计算当前真实 token 数 (而不是 len 的条数)
        self._current_capacity = self._calculate_tokens()
        self._threshold = self._max_capacity * self._RATE

    # 提供一个属性，随时生成列表
    @property
    def context(self) -> list[ChatCompletionMessageParam]:
        # 每次访问 self.context 时，按插入顺序返回所有的值
        # 这个要返回可以直接发送给 LLM 的 list[ChatCompletionMessageParam]
        context: list[ChatCompletionMessageParam] = []
        for k,v in self._context_dict.items():
            context.extend(v["message"])
        return context

    def _calculate_tokens(self) -> int:
        """
        用来计算当前的历史对话信息的 token 数量, 如果超过 50%，就使用合适的算法清理历史对话
        :return: token 个数
        """
        total_tokens = 0
        for turn in self._context_dict.values():
            # turn 里面的 message 也是一个列表
            current_tokens = 0
            for message in turn.get('message', []): # type:ignore
                # 复用单条消息的算法：固定开销 + 正文 token。
                # （以前这里直接 content = message.get('content', '')，
                #   遇到 content=None 的消息（比如只带 tool_calls 的 assistant 消息）
                #   会在 encode(None) 上抛 TypeError。）
                current_tokens += self._calculate_single_message_tokens(message)
            total_tokens += current_tokens
            turn['tokens'] = current_tokens
        return total_tokens

    def _calculate_single_message_tokens(self, message: ChatCompletionMessageParam) -> int:
        """
        只计算单条消息的 token 数（包含 OpenAI 的格式固定开销）
        :param message: ``ChatCompletionMessageParam`` 类型的消息
        :return: token 数量
        """
        tokens = 4
        if isinstance(message, dict):
            content = message.get('content', '')
            # 某些消息可能只有 role 没有 content（比如 tool_calls 或 function call）
            if content is None:
                content = str(message)
        else:
            content = str(message)
        # 调用 API 把文本变成列表
        tokens += len(self._encoder.encode(content))
        return tokens

    def add_message(self, message: ChatCompletionMessageParam, turn_id: int) -> None:
        """添加新消息, 要指明是哪一轮的消息"""
        if turn_id == 0:
            raise ValueError("turn_id 不能为 0")  # 直接抛出错误给 UI

        if turn_id not in self._context_dict:
            # 安全的初始化新轮次
            self._context_dict[turn_id] = {
                "turn_id": turn_id,
                "tokens": 0,
                "message": []
            }
        # 这里拿到的绝对是安全的字典
        context = self._context_dict[turn_id]
        context.get("message",[]).append(message) # type: ignore
        # 只计算新加进来的这一条，然后累加
        new_tokens = self._calculate_single_message_tokens(message)
        current_tokens = context.get("tokens", 0)
        context["tokens"] = current_tokens + new_tokens #type:ignore
        self._current_capacity += new_tokens

        # 触发限制逻辑
        if self._current_capacity > self._max_capacity * self._RATE:
            self._truncate_history()

    #--------------------------------------------------------------------------------------------
    # 这个是用于在短期会话里面的存储使用的，长期记忆，是本地的存储容器，至于为什么也要设置给基类容量是因为要加载长期记忆进入短期里面
    #--------------------------------------------------------------------------------------------
    def _truncate_history(self):
        """
        执行截断：保留 System Prompt + 尽可能多的"最近"消息，直到占用率回落到 70% 以下。
        Update: 采用轮次截断算法，避免LLM报 400 Bad Request。所有的信息带有本次 Session 的 turn_id 信息。后续可考虑扩展 Session 层
        """
        if self._current_capacity <= self._threshold:
            return

        # 从第2条消息往后减
        turn_ids = list(self._context_dict.keys())
        for turn_id in turn_ids[1:]:
            if self._current_capacity > self._threshold:
                current_tokens = self._context_dict[turn_id]["tokens"]
                if len(self._context_dict) <= 2:
                    # 一条都塞不下时，至少保留最新的一条，避免上下文被清空
                    break
                self._context_dict.pop(turn_id)
                self._current_capacity -= current_tokens
            else:
                break

        # 旧轮次都丢光了还是超阈值 → 说明**当前这一轮自己**就太大了
        # （一次提问里 ReAct 循环了很多步、工具结果特别长）。
        # 这时只能从轮次内部裁。
        if self._current_capacity > self._threshold:
            self._trim_current_turn()

    def _trim_current_turn(self) -> None:
        """当前轮次内部裁剪：丢掉最老的完整「助手发言 + 后续反馈」。

        为什么按组丢，而不是按条丢：
            按条丢会把一轮问答劈成两半 —— 比如 assistant 发了 tool_calls，
            但对应的 tool 结果被丢掉了，API 会直接报 400。
            按「assistant + 它后面的 tool / observation」整组丢就不会留残缺序列。

        为什么保留第一条消息：
            那一组之前的第一条是**用户这次的提问** ——
            丢了模型就不知道自己在回答什么。
        """
        turn_ids = list(self._context_dict.keys())
        if len(turn_ids) < 2:
            return

        turn = self._context_dict[turn_ids[-1]]
        messages: list = turn.get("message", [])  # type:ignore
        if len(messages) <= 1:
            return

        head, rest = messages[0], messages[1:]

        # 按「assistant 消息 + 它后面跟的反馈」分组
        groups: list[list] = []
        current: list = []
        for message in rest:
            if isinstance(message, dict) and message.get("role") == "assistant" and current:
                groups.append(current)
                current = []
            current.append(message)
        if current:
            groups.append(current)

        # 至少留一组（最新的一组通常装着最终答案）
        while len(groups) > 1 and self._current_capacity > self._threshold:
            group = groups.pop(0)
            dropped_tokens = sum(self._calculate_single_message_tokens(m) for m in group)
            turn["tokens"] = turn.get("tokens", 0) - dropped_tokens  # type:ignore
            self._current_capacity -= dropped_tokens

        turn["message"] = [head] + [m for group in groups for m in group]  # type:ignore

    def clear(self):
        """
        清空对话记录，但保留 System Prompt。
        注意：context 必须还是一个 list —— 之前写成 self.context = self.context[0]，
        把 list 换成了那一条 dict，后面再 add_message 就会报
        AttributeError: 'dict' object has no attribute 'append'。
        """
        self._context_dict = { 0 : self._context_dict[0]}
        self._current_capacity = self._context_dict[0]["tokens"]