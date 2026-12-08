"""
**Long term memory**，把对话记录持久化到磁盘：程序退出之后，下次启动还能把历史读回来。
### Focus on:
    - 这个 Long Term Memory 并不是真正意义上的长期记忆。主要是还会实现会话分层，现在主要是用来存储单次会话下的一轮 question & answer
"""
from openai.types.chat import ChatCompletionMessageParam
import json
import os
import tempfile

from .errors import LoadMemoryError, PathParameterError, SaveMemoryError

class LongTermMemory:

    # 长期记忆文件的大小上限：10 MB。
    # （以前这里写的是 10，注释却说是「MB == 10,485,760 byte」—— 数值和单位对不上，
    #   而且这个常量当时根本没被任何代码用过。）
    _MAX_CAPACITY_BYTE = 10 * 1024 * 1024
    def __init__(self, dir_name: str = "memory" ,file_name: str = "memory.json"):

        self.file_path = LongTermMemory._join_file_path("./",dir_name,file_name)

        # 现在的长期记忆要维护一个自己独有的 list，和基类的分开，避免混淆. 用来专门记忆 question-answer
        self._qa_memory: list[ChatCompletionMessageParam] = []
        self._history_qa_memory: list[ChatCompletionMessageParam] = []

        if self.file_path == "":
            raise PathParameterError("传入文件参数有误",self.file_path)

    # ------------------------------------------------------------------
    # 记忆的读写
    # ------------------------------------------------------------------
    def append_new_qa(self, messages: list[ChatCompletionMessageParam]) -> None:
        """把若干条消息追加进长期记忆，并按容量裁剪（丢最老的那几条）。

        裁剪的粒度是「一问一答」两条消息 —— 半个问答（只有提问、没有回答）
        对模型没有意义，留着反而占地方。
        """
        for message in messages:
            self._qa_memory.append(message)
        self._trim_in_memory()

    def _trim_in_memory(self) -> None:
        """内存队列超出容量预算时，丢最老的一问一答。"""
        while len(self._qa_memory) > 2 and self._size_in_byte(self._qa_memory) > self._MAX_CAPACITY_BYTE:
            self._qa_memory = self._qa_memory[2:]

    @staticmethod
    def _size_in_byte(data: list) -> int:
        """序列化之后占多少字节。"""
        return len(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))

    def get_history(self) -> list[ChatCompletionMessageParam]:
        return self._history_qa_memory

    def get_qa_memory(self) -> list[ChatCompletionMessageParam]:
        return self._qa_memory

    def save_memory(self) -> None:
        """把对话记录写到磁盘（只存对话记录，System Prompt 不落盘）。

        写入策略：**读出 → 合并 → 整体原子替换**。

        以前是往文件末尾「插字符串」，那套做法有三个坑：
            1. 队列为空时照样去插，插出一个尾随逗号（``[...,]``）→ 文件变成非法 JSON，
               之后每次 load_memory 都抛 LoadMemoryError，这份历史就再也读不回来了；
            2. 文件已经损坏（末尾不是 ``]``）时，插入逻辑什么都不做，
               但代码照样把内存里的队列清空 → 静默丢数据；
            3. 靠指针定位 + 不 truncate，文件一旦比新内容短就会残留旧尾巴。

        现在改成整体重写：先写临时文件，再 os.replace 原子替换。
        任何一步失败都**保留内存里的队列**（由上层报错，绝不假装成功）。
        """
        if not self._qa_memory:
            # 没有要写的东西就直接返回。
            # 关键：绝不能拿着空列表去「追加」—— 那会写出 ",]" 这种非法 JSON。
            # （空队列也不该把磁盘上已有的记录清掉。）
            return

        directory = os.path.dirname(self.file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        existing = self._read_existing()
        merged = existing + list(self._qa_memory)
        self._trim_to_capacity(merged)

        try:
            self._write_atomically(merged)
        except (FileNotFoundError, NotADirectoryError, OSError) as e:
            raise SaveMemoryError(f"未能使用save_memory保存本地记忆，出现问题: {type(e)}", self.file_path) from e

        # 只有真正落盘成功，才清空队列
        self._qa_memory = []

    def _read_existing(self) -> list:
        """读出磁盘上已有的记录。文件不存在（或为空）→ 空列表。

        文件已经损坏时**不**默默覆盖：覆盖 = 把仅存的历史直接抹掉。
        这里直接抛错，让上层知道「保存失败」，同时内存里的队列原封不动。
        """
        if not os.path.isfile(self.file_path) or os.path.getsize(self.file_path) == 0:
            return []

        try:
            with open(self.file_path, 'r', encoding='utf-8') as infile:
                data = json.load(infile)
        except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError, OSError) as e:
            raise SaveMemoryError(
                f"未能使用save_memory读取本地记忆，出现问题: {type(e)}；"
                f"原文件已保留，请先修复或删除它再保存",
                self.file_path) from e

        if not isinstance(data, list):
            raise SaveMemoryError("本地记忆文件格式不对（不是数组）；原文件已保留，请先修复或删除它再保存",
                                  self.file_path)

        return data

    def _trim_to_capacity(self, data: list) -> None:
        """超出容量预算时，丢最老的一问一答（原地修改）。"""
        while len(data) > 2 and self._size_in_byte(data) > self._MAX_CAPACITY_BYTE:
            del data[0:2]

    def _write_atomically(self, data: list) -> None:
        """先写临时文件，再原子替换 —— 中途崩了也不会留下半个文件。"""
        directory = os.path.dirname(self.file_path) or "."
        fd, tmp_path = tempfile.mkstemp(prefix=".memory-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as outfile:
                json.dump(data, outfile, ensure_ascii=False, indent=2)
                outfile.flush()
                os.fsync(outfile.fileno())
            os.replace(tmp_path, self.file_path)
        except BaseException:
            # 写失败就把临时文件清掉，别在目录里留垃圾
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

    def load_memory(self) -> bool:
        """
        从磁盘读回对话记录。

        文件不存在 / 内容损坏时**抛 LoadMemoryError**（不是返回 False）：
            调用方 src/agent/base.py 会捕获 AgentMemoryError 并把错误提示给用户，
            Agent 不会因为一个坏文件直接崩掉，但也不会假装「没有历史」而把坏文件覆盖掉。
        文件能解析、但顶层不是数组时返回 False（说明这不是我们写的记忆文件）。
        """
        try:
            with open(self.file_path, 'r', encoding='utf-8') as infile:
                data = json.load(infile)
        except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError, OSError) as e:
            raise LoadMemoryError(f"未能使用load_memory加载本地记忆，出现问题: {type(e)}",self.file_path)

        if not isinstance(data, list):
            return False

        history = [
            msg for msg in data
            if isinstance(msg, dict)  and "role" in msg and "content" in msg
        ]
        self._history_qa_memory = history #type:ignore

        return True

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

    def clear(self):
        try:
            os.remove(self.file_path)
            self._history_qa_memory = []
            self._qa_memory = []
        except FileNotFoundError:
            pass  # 文件本来就不存在，忽略即可