"""
**Long term memory**，把对话记录持久化到磁盘：程序退出之后，下次启动还能把历史读回来。
### Focus on:
    - 这个 Long Term Memory 并不是真正意义上的长期记忆。主要是还会实现会话分层，现在主要是用来存储单次会话下的一轮 question & answer
"""
from openai.types.chat import ChatCompletionMessageParam
import os,json
from .errors import PathParameterError,LoadMemoryError

class LongTermMemory:

    _MAX_CAPACITY_BYTE = 10 # MB == 10,485,760 byte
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
        """把若干条消息追加进长期记忆，并按容量裁剪（丢最老的那几条）。"""
        for message in messages:
            self._qa_memory.append(message)

    def get_history(self) -> list[ChatCompletionMessageParam]:
        return self._history_qa_memory

    def get_qa_memory(self) -> list[ChatCompletionMessageParam]:
        return self._qa_memory

    def save_memory(self) -> None:
        """把对话记录写到磁盘（只存对话记录，System Prompt 不落盘）。"""
        directory = os.path.dirname(self.file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        try:
            self._append_to_json_array(self._qa_memory)
            self._qa_memory = []
        except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError, OSError) as e:
            raise e

    def _append_to_json_array(self, data: list[ChatCompletionMessageParam]) -> None:
        # 如果文件不存在、或者不是个文件、或者是个空文件
        if not os.path.isfile(self.file_path) or os.path.getsize(self.file_path) == 0:
            with open(self.file_path, 'w', encoding='utf-8') as outfile:
                json.dump(data, outfile, ensure_ascii=False, indent=2)
            return

        new_json_str:str = json.dumps(data, ensure_ascii=False, indent=2)[1:-1]

        with open(self.file_path, 'r+', encoding='utf-8') as f:
            # 获取文件指针，并将其移动到末尾
            f.seek(0,os.SEEK_END)
            pos = f.tell() - 1 # 这里是获取最后一个字符的索引位置，f.tell()只能指向下个写入的位置
            # 寻找到 ']' 的位置
            while pos >= 0:
                f.seek(pos)
                char = f.read(1)
                if char not in [' ', '\n', '\r', '\t']:
                    break
                pos -= 1

            # 找到了 ']]
            # 此时 char 应该是 ']'
            if char == ']':
                # 3. 判断 `]` 前面是不是 `[`（说明是空数组 `[]`）
                # 往前再找非空白字符
                pos -= 1
                while pos >= 0:
                    f.seek(pos)
                    char = f.read(1)
                    if char not in (' ', '\n', '\r', '\t'):
                        break
                    pos -= 1

                if char == '[':
                    # 空数组，不需要加逗号
                    insert_str = new_json_str
                else:
                    # 不是空数组，前面有内容，需要加逗号
                    insert_str = ","  + new_json_str

                # 4. 将指针移动到 ']' 的位置（覆盖它）
                f.seek(pos + 1)
                    # 写入逗号（如果需要）+ 新数据 + 结尾的 ]
                f.write(insert_str + "\n]")

    def load_memory(self) -> bool:
        """
        从磁盘读回对话记录。
        文件不存在 / 内容损坏时返回 False（不抛异常，也不清空已有的上下文），
        这样 Agent 启动时不会因为一个坏文件直接崩掉。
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