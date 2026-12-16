"""
Token 统一计数模块，在整个项目的使用时，会用到2个不同的 token 计数器：
    1. tiktoken 的计数规则。用于给LLM设计上下文窗口
    2. from transformers import AutoTokenizer 使用 HuggingFace 下的自动计数器，可以统一RAG模块下token计数，利用 chunk 的划分
"""
import os

DEFAULT_EMBED_MODEL = "BAAI/bge-small-zh-v1.5"

class TokenCounter:
    """给 chunker 算 token 预算，必须与 embedding 模型使用同一个 tokenizer。"""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL, offline: bool = True):
        self.model_name = model_name
        self._hf = None
        self._tiktoken = None
        if offline: # 处于默认的离线模式
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            from transformers import AutoTokenizer
            self._hf = AutoTokenizer.from_pretrained(model_name)
        except Exception:
            # 本地没有这个模型的缓存
            import tiktoken
            self._tiktoken = tiktoken.encoding_for_model("gpt-4o")

    def count(self,text: str = "") -> int:
        if not text:
            return 0
        if self._hf:
            return len(self._hf.encode(text, add_special_tokens=False))
        return len(self._tiktoken.encode(text))

    def __call__(self,text: str = ""):
        """这是python里面的魔法方法，可以使用实例化的对象和函数一样使用"""
        return self.count(text)

# 可以使用默认的计数对象
default_tokenizer = TokenCounter()

__all__ = ["TokenCounter","default_tokenizer"]
__version__ = "0.0.1"
__author__ = "tmt"
__license__ = "MIT"
__title__ = "tokenizer"