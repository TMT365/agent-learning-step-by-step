from src.llm import LLM
from src.memory import ShortTermMemory, LongTermMemory

class Agent:
    def __init__(self, llm: LLM, max_steps: int = 5, max_retry_count: int = 3,history_turns: int = 10):
        self._llm = llm
        self._max_steps = max_steps
        self._max_retry_count = max_retry_count
        self._history_turns = history_turns

        self._long_memory: LongTermMemory = LongTermMemory({
            "role": "system",
            "content": ""
        }, 4096)

        self._history: list[dict] = []

        if self._long_memory.load_memory():
            # multiple 2 是因为一问一答是2轮记录
            self._history = self._long_memory.get_history()[-self._history_turns * 2:]

        self._context: ShortTermMemory

    @staticmethod
    def _format_history(history: list[dict]) -> str:
        """长期记忆里的历史问答渲染成一段可以塞进 system prompt 的文本。"""
        if not history:
            return ""

        lines = ["以下是之前几轮对话的记录（回答问题时可以引用其中的事实）:"]
        for message in history:
            role = message.get("role", "assistant")
            content = str(message.get("content", "")).strip()
            if content:
                lines.append(f"{role}: {content}")

        if len(lines) == 1:
            return ""
        # 前后各留一个空行，方便和模板里其它段落隔开
        return "\n" + "\n".join(lines) + "\n"

    def _save_to_long_memory(self, question: str, answer: str) -> None:
        """把这一轮问答写进长期记忆（存盘失败不影响主流程）。"""
        try:
            self._long_memory.append_history([
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ])
            self._long_memory.save_memory()
        except Exception as e:
            print(f"[长期记忆] 保存失败: {e}")

    def clear(self):
        self._context.clear()