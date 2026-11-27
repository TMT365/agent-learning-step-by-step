"""
**Long term memory**，把对话记录持久化到磁盘：程序退出之后，下次启动还能把历史读回来。
"""
from typing import override
from openai.types.chat import ChatCompletionSystemMessageParam
from .base import Memory
import os,json
# from pathlib import Path

class LongTermMemory(Memory):
    def __init__(self, system_prompts: ChatCompletionSystemMessageParam, capacity: int = 8080, dir_name: str = "memory" ,file_name: str = "memory.json"):

        super().__init__(system_prompts, capacity)

        self.file_path = LongTermMemory._join_file_path("./",dir_name,file_name)

        if self.file_path == "":
            print(f"传入文件参数有误 dir_path: ./, dir_name:{dir_name}, file_name:{file_name}")

    # ------------------------------------------------------------------
    # 记忆的读写
    # ------------------------------------------------------------------
    def append_history(self, messages: list[dict]) -> None:
        """把若干条消息追加进长期记忆，并按容量裁剪（丢最老的那几条）。"""
        for message in messages:
            self.context.append(message)
            # 增量更新 token 计数：不然 _trim_history 里的 while 判断用的是旧值，
            # 根本不会真的裁剪（只是最后重算了一次）。
            self._current_capacity += self._calculate_single_message_tokens(message)
        self._trim_history()

    def get_history(self) -> list[dict]:
        """返回除 System Prompt 之外的对话记录。"""
        return list(self.context[1:])

    def save_memory(self) -> None:
        """把对话记录写到磁盘（只存对话记录，System Prompt 不落盘）。"""
        directory = os.path.dirname(self.file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.file_path, 'w', encoding='utf-8') as outfile:
            json.dump(self.get_history(), outfile, indent=2, ensure_ascii=False)

    def load_memory(self) -> bool:
        """
        从磁盘读回对话记录。
        文件不存在 / 内容损坏时返回 False（不抛异常，也不清空已有的上下文），
        这样 Agent 启动时不会因为一个坏文件直接崩掉。
        """
        try:
            with open(self.file_path, 'r', encoding='utf-8') as infile:
                data = json.load(infile)
        except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError, OSError):
            return False

        if not isinstance(data, list):
            return False

        history = [
            message for message in data
            if isinstance(message, dict) and "role" in message and "content" in message
        ]
        self.context = [self.context[0]] + history
        self._current_capacity = self._calculate_tokens()
        return True

    def _trim_history(self) -> None:
        """按容量裁剪历史：丢最老的消息，直到占用率回落到 80% 以下。"""
        threshold = self._max_capacity * 0.8
        while len(self.context) > 2 and self._current_capacity > threshold:
            removed = self.context.pop(1)
            self._current_capacity -= self._calculate_single_message_tokens(removed)
        self._current_capacity = self._calculate_tokens()

    @classmethod
    def _join_file_path(cls, dir_path: str, dir_name: str, file_name: str) -> str:

        cwd = os.getcwd()
        # 执行py的目录
        script_dir = os.path.dirname(os.path.realpath(__file__))

        if os.path.isabs(dir_path):
            base_dir = os.path.join(dir_path, dir_name)
        elif dir_path :
            base_dir = os.path.join(cwd, dir_path,dir_name)
        else:
            base_dir = os.path.join(script_dir,dir_name)

        final_file_path = os.path.join(base_dir,file_name)

        if base_dir and not os.path.exists(base_dir):
            # 3. 创建目录。exist_ok=True 意味着如果目录已经存在（比如被其他线程抢先创建了），也不会报错
            os.makedirs(base_dir, exist_ok=True)

        return os.path.normpath(final_file_path)

    @override
    def clear(self):
        try:
            os.remove(self.file_path)
        except FileNotFoundError:
            pass  # 文件本来就不存在，忽略即可