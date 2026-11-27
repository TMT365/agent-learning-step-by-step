"""
**Short term memory**, 用来为我自定义的 Agent 提供上下文存储记忆模块。只能在程序运行时保持记忆，且有上限，运行内存不可能无限大。但是用于单轮对话模拟记忆即可。并不是所有的记忆都是要存储的
"""
from typing import override

from openai.types.chat import ChatCompletionSystemMessageParam
from .base import Memory

class ShortTermMemory(Memory):
    def __init__(self, system_prompts: ChatCompletionSystemMessageParam, capacity: int = 8080):
        super().__init__(system_prompts, capacity)

    @override
    def clear(self):
        """
        清空对话记录，但保留 System Prompt。
        注意：context 必须还是一个 list —— 之前写成 self.context = self.context[0]，
        把 list 换成了那一条 dict，后面再 add_message 就会报
        AttributeError: 'dict' object has no attribute 'append'。
        """
        self.context = [self.context[0]]
        self._current_capacity = self._calculate_tokens()
