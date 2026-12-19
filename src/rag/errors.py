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


class IngestError(RAGError):
    """摄取链路失败：参数错误、语料目录不合法、索引损坏或后端不可用。

    与 ``LoadError`` 的区别：``LoadError`` 是**单个文档**读不出来（被 loader
    记入 ``skipped``，不中断整批）；``IngestError`` 是**整条摄取链路**失败，
    应当中止并向上报告。
    """


__all__ = ["RAGError","LoadError","BinaryFileError","EncryptedPDFError","IngestError"]
__version__ = "0.0.1"
__author__ = "tmt"
__license__ = "MIT"
__title__ = "errors"