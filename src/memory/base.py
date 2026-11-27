"""
**memory** 这是我自定义 Agent 记忆存储的基类，目前有2个子类。
"""
from openai.types.chat import ChatCompletionSystemMessageParam,ChatCompletionMessageParam
import tiktoken
from abc import ABC, abstractmethod # 让父类继承 ABC，就可以使用注解@abstractmethod，控制子类必须实现虚函数，这个也行 raise NotImplementedError("子类必须实现 _calculate_tokens 方法！")

class Memory(ABC):
    def __init__(self, system_prompts: ChatCompletionSystemMessageParam ,capacity):
        self.context = [system_prompts]
        self._max_capacity = capacity
        # 1. 初始化编码器 (假设你用 gpt-4o，它会自动选 o200k_base)
        # 如果你不知道模型名，可以用 tiktoken.get_encoding("cl100k_base")
        self._encoder = tiktoken.encoding_for_model("gpt-4o")
        # 2. 计算当前真实 token 数 (而不是 len 的条数)
        self._current_capacity = self._calculate_tokens()

    def _calculate_tokens(self) -> int:
        """
        用来计算当前的历史对话信息的 token 数量, 如果超过 80%，就使用合适的算法清理历史对话
        :return: token 个数
        """
        total_tokens = 0
        for message in self.context:
            total_tokens += 4  # 每条消息的固定开销
            # 注意：message 可能是 dict 也可能是对象，这里以 dict 为例
            # 如果是 ChatCompletionMessageParam，你需要取 message['content']
            content = message.get('content', '') if isinstance(message, dict) else str(message)

            # 核心 API：encode 把文本变成 token 列表，len 数列表长度
            total_tokens += len(self._encoder.encode(content))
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

    def add_message(self, message):
        """添加新消息，并 O(1) 更新总量"""
        self.context.append(message)

        # 只计算新加进来的这一条，然后累加
        new_tokens = self._calculate_single_message_tokens(message)
        self._current_capacity += new_tokens

        # 触发限制逻辑
        if self._current_capacity > self._max_capacity * 0.8:
            self._truncate_history()

    def _truncate_history(self):
        """
        执行截断：保留 System Prompt + 尽可能多的"最近"消息，直到占用率回落到 80% 以下。

        之前的写法是"固定保留最近 N 条"，有两个问题：
        1) 截断完占用率依然 >80%，于是后面每来一条消息都会再次触发全量重算（O(n^2)）；
        2) 条数和 token 数不挂钩，同样是 10 条，长短消息的效果天差地别。
        现在改成"从最新往回塞，塞到 80% 阈值为止"：既保证占用率真的降下来，
        又保证最新的消息一定留在上下文里。
        """
        threshold = self._max_capacity * 0.8
        if self._current_capacity <= threshold:
            return

        system_message: ChatCompletionSystemMessageParam = self.context[0]
        kept: list = [system_message]
        tokens = self._calculate_single_message_tokens(system_message)

        # 从最新的消息往前加，加到阈值为止
        for message in reversed(self.context[1:]):
            message_tokens = self._calculate_single_message_tokens(message)
            if tokens + message_tokens > threshold:
                break
            kept.insert(1, message)  # insert(1) 保证顺序和原来一致
            tokens += message_tokens

        # 一条都塞不下时，至少保留最新的一条，避免上下文被清空
        if len(kept) == 1 and len(self.context) > 1:
            kept.insert(1, self.context[-1])

        self.context = kept
        # 截断后必须重新计算（或减去被删掉的 token），因为总数变了
        self._current_capacity = self._calculate_tokens()

    @abstractmethod
    def clear(self):
        pass
