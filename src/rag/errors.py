"""
RAG 模块的自定义异常。

约定：所有异常都继承 ``RAGError``，上层可以用一条 ``except RAGError`` 兜住整个 RAG 链路；
``LoadError`` 及其子类只表示“这个文件读不出来”，由 ``DocumentLoader.load`` 记入
``LoadResult.skipped``，不会让整批加载失败。
"""


class RAGError(Exception):
    """RAG 模块所有异常的基类。"""


class LoadError(RAGError):
    """单个文档加载失败（编码、格式、损坏、加密等）。"""


class BinaryFileError(LoadError):
    """文件内容疑似二进制，却带着文本类后缀。"""


class EncryptedPDFError(LoadError):
    """PDF 已加密且密码无效。"""


__all__ = ["RAGError","LoadError","BinaryFileError","EncryptedPDFError"]
__version__ = "0.0.1"
__author__ = "tmt"
__license__ = "MIT"
__title__ = "errors"