"""
BM25 是一个经典的信息检索算法，基于词频（TF）和逆文档频率（IDF）来评估文档与查询的相关性。它对精确关键词匹配非常有效，但不理解同义词和语义关系。
为什么需要这个 BM25 来建立稀疏索引呢？只靠 Dense（embedder.py）不可以吗？
当然是不行的，纯向量化（Dense Retrieval）在很多场景下确实够用，但 BM25 补的是向量化天生不擅长的短板。

**语义漂移** : Dense Retrieval 擅长捕捉语义的相似性，但是对精确的关键词匹配不够敏感。比如用户问"Error 404 怎么解决"，
向量检索可能返回关于"HTTP 错误"的通用介绍，而不是包含"404"这个具体关键词的文档。

BM25 可以弥补这个缺点，它可以精确的匹配到专业名词和关键字。所以我们会采用2者混合使用的方式一起返回结果。
"""
import math
from numbers import Integral
from typing import Any
import jieba
from rank_bm25 import BM25L
from .errors import RAGError
from .types import Chunk, ScoredChunk

STOPWORDS = set("的 了 是 在 和 与 及 或 等 。 ， ！ ？ 、 ； ： “ ” ‘ ’ （ ）".split())


def tokenize(text: str) -> list[str]:
    """将传入的 Chunk.text 进行 Jieba 的分词"""
    # 首先将 text 变成 str
    if text is None:
        return []       # 不要相信编译器给的类型注解
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    try:
        seg_list = jieba.lcut_for_search(text)  # 搜索引擎模式，召回更高
        return [word for word in seg_list if word.strip() and word not in STOPWORDS]
    except (AttributeError, TypeError) as exc:
        raise RAGError(f"Jieba.lcut_for_search() 加载 text : {text} 出现错误") from exc


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k <= 0:
        raise ValueError("top_k 必须为正整数")
    return int(top_k)


def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
    # 与 VectorStore 一致：键必须存在且等值，多个字段为 AND
    return all(key in metadata and metadata[key] == value for key, value in filters.items())


def _build_bm25(tokenized: dict[int, list[str]]) -> tuple[BM25L | None, list[int]]:
    """按有效 token 构建稀疏索引，并返回与语料位置一一对应的 int_id 列表。"""
    active_ids = [int_id for int_id, words in tokenized.items() if words]
    if not active_ids:
        return None, []

    corpus = [tokenized[int_id] for int_id in active_ids]
    # BM25L 的 IDF 为正；避免 BM25Okapi 在小语料/高频词上出现负 IDF，
    # 导致真正命中的文档得到负分而被零分文档排在后面。
    return BM25L(corpus), active_ids


class BM25Index:
    """
    BM25 稀疏索引：支持中文分词、按文档删除、按 (doc_id, chunk_id) 更新和 metadata 等值过滤。

    分数是未归一化的 BM25 分数，只返回有命中的项；无命中和空库返回 []。
    排序规则与向量存储一致：按 (-score, doc_id, chunk_id) 稳定排序后取 top_k。
    """
    def __init__(self):

        self._next_id = 0
        self.bm25: BM25L | None = None
        # 这里维护一个 int_id ----> Jieba 分词后的列表， 以后的增删改查都可以通过这个来维护
        self.int_id_to_tokenized: dict[int, list[str]] = {}
        # chunk_id 只在文档内唯一，索引主键必须带 doc_id 组成复合键
        self.chunk_key_to_int: dict[tuple[str, str], int] = {}
        self.int_id_to_chunk: dict[int, Chunk] = {}
        self.doc_id_to_ints: dict[str, set[int]] = {}

        self._activate_ids: list[int] = []    # 维护一个每次重建后真正的存活 int_id

    # ------------------------------------------------------------------------- add Chunk
    def add(self, chunks: list[Chunk]) -> None:
        chunks = list(chunks)
        if not chunks:
            return

        chunk_keys = [(chunk.doc_id, chunk.chunk_id) for chunk in chunks]
        if len(set(chunk_keys)) != len(chunk_keys):
            raise ValueError("同一批次不能包含重复的 (doc_id, chunk_id)")

        # 1) 先完成校验和分词，暂不修改任何实例状态
        plans: list[tuple[Chunk, int]] = []
        plane_tokenizes: list[list[str]] = []
        next_id = self._next_id
        for chunk in chunks:
            int_id = self.chunk_key_to_int.get((chunk.doc_id, chunk.chunk_id))
            if int_id is None:
                int_id = next_id
                next_id += 1
            tokenized = tokenize(chunk.text)
            plane_tokenizes.append(tokenized)
            plans.append((chunk, int_id))

        # 2) 在副本上维护映射并构建新索引，全部成功后再一次性提交
        new_tokenized = dict(self.int_id_to_tokenized)
        new_chunk_key_to_int = dict(self.chunk_key_to_int)
        new_int_id_to_chunk = dict(self.int_id_to_chunk)
        new_doc_id_to_ints = {
            doc_id: set(int_ids) for doc_id, int_ids in self.doc_id_to_ints.items()
        }
        for plan, tokenized in zip(plans, plane_tokenizes):
            chunk = plan[0]
            int_id = plan[1]
            new_chunk_key_to_int[(chunk.doc_id, chunk.chunk_id)] = int_id
            new_int_id_to_chunk[int_id] = chunk
            new_doc_id_to_ints.setdefault(chunk.doc_id, set()).add(int_id)
            new_tokenized[int_id] = tokenized

        new_bm25, new_active_ids = _build_bm25(new_tokenized)

        self._next_id = next_id
        self.int_id_to_tokenized = new_tokenized
        self.chunk_key_to_int = new_chunk_key_to_int
        self.int_id_to_chunk = new_int_id_to_chunk
        self.doc_id_to_ints = new_doc_id_to_ints
        self.bm25 = new_bm25
        self._activate_ids = new_active_ids

    def delete(self, doc_id: str) -> None:
        """按文档 id 删除它的全部 chunk 和 tokenized；文档不存在时为空操作。"""
        int_ids = self.doc_id_to_ints.get(doc_id)
        if not int_ids:
            return

        new_tokenized = dict(self.int_id_to_tokenized)
        new_chunk_key_to_int = dict(self.chunk_key_to_int)
        new_int_id_to_chunk = dict(self.int_id_to_chunk)
        new_doc_id_to_ints = {
            key: set(value)
            for key, value in self.doc_id_to_ints.items()
            if key != doc_id
        }
        for int_id in int_ids:
            chunk = new_int_id_to_chunk.pop(int_id, None)
            if chunk is not None:
                new_chunk_key_to_int.pop((chunk.doc_id, chunk.chunk_id), None)
            new_tokenized.pop(int_id, None)

        new_bm25, new_active_ids = _build_bm25(new_tokenized)

        self.int_id_to_tokenized = new_tokenized
        self.chunk_key_to_int = new_chunk_key_to_int
        self.int_id_to_chunk = new_int_id_to_chunk
        self.doc_id_to_ints = new_doc_id_to_ints
        self.bm25 = new_bm25
        self._activate_ids = new_active_ids

    def count(self) -> int:
        return len(self.int_id_to_tokenized)

    def search(
        self,
        question: str,
        top_k: int = 50,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """检索最多 top_k 个命中 chunk；filters 为 metadata 的精确等值 AND 过滤。"""
        top_k = _validate_top_k(top_k)
        q = tokenize(question)
        if not q or self.bm25 is None:
            return []

        scores = self.bm25.get_scores(q)
        candidates: list[tuple[float, str, str, Chunk]] = []
        for pos, raw_score in enumerate(scores):
            score = float(raw_score)
            if score <= 0.0 or not math.isfinite(score):
                continue
            int_id = self._activate_ids[pos]
            chunk = self.int_id_to_chunk.get(int_id)
            if chunk is None:
                continue
            if filters and not _matches_filters(chunk.metadata, filters):
                continue
            candidates.append((score, chunk.doc_id, chunk.chunk_id, chunk))

        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [
            ScoredChunk(chunk=chunk, score=score)
            for score, _, _, chunk in candidates[:top_k]
        ]

    def query(
        self,
        question: str,
        top_k: int = 50,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """兼容旧方法名，等价于 search。"""
        return self.search(question, top_k=top_k, filters=filters)

    def _rebuild(self) -> None:
        """按当前 tokenized 映射重建索引（add/delete 已自动维护索引）。"""
        self.bm25, self._activate_ids = _build_bm25(self.int_id_to_tokenized)