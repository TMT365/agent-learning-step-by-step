from dataclasses import dataclass, field
from typing import Literal, TypeAlias

MetadataValue: TypeAlias = str | int | float | bool | None
Metadata: TypeAlias = dict[str, MetadataValue]

@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    text: str
    metadata: Metadata = field(default_factory=dict)
    #   source: 文件路径；title: 文档标题；updated_at: mtime；type: txt/md/pdf/docx

@dataclass
class LoadResult:
    documents: list[Document]
    invalid_paths: list[str]
    skipped: list[tuple[str, str]]   # (path, reason)
    # 软链信息：(绝对路径, os.readlink 读到的原始目标)
    # 软链文件会被正常索引；软链目录的内容不会被索引（os.walk 默认不跟随软链目录），
    # 必须显式上报，不能让"内容被静默丢弃"这件事只存在于调用方的记忆里。
    symlinked_files: list[tuple[str, str]] = field(default_factory=list)
    symlinked_dirs: list[tuple[str, str]] = field(default_factory=list)



@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: Metadata = field(default_factory=dict)
    # metadata: index, source, section, page, token_count, oversize

@dataclass(frozen=True, slots=True)
class Heading:
    level: int = 0
    text: str = ""

@dataclass(slots=True)
class Block:
    """这个是用来作为文本Chunk的中间层，把结构存下来"""
    kind: Literal["heading", "paragraph","sentence", "table", "code"]
    text: str   # 具体的内容，这里是不管多大都会塞入
    level: int = 0  # 这是只有在 heading 时才能使用，取值范围是 [1,6]
    section: str = ""   # 这是存面包屑路径，这是第几个章节下的，" 部署 > 环境变量 "
    page: int | None = None  # 来自 [[page:n]], 似乎只有 pdf 用的到（现在）
    atomic: bool = False  # 表格/代码块不切

@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    dense_rank: int | None = None  # 向量召回名次（1 起）
    sparse_rank: int | None = None  # BM25 召回名次
    rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query: str
    hits: list[ScoredChunk]
    stats: dict[str, float] = field(default_factory=dict)
    #   {"dense_candidates": 50, "sparse_candidates": 50, "rerank_ms": 120.0, "total_ms": 180.0}

__all__ = ["Document","LoadResult","Chunk","Block","Heading","ScoredChunk"]
__version__ = "0.0.1"
__author__ = "tmt"
__license__ = "MIT"
__title__ = "types"
