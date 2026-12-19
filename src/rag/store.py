"""VectorStore：向量入库、相似度检索与按文档删除。

公共契约（FaissVectorStore / ChromaDBVectorStore 一致）：
- ``upsert(chunks, vectors)``：``vectors`` 为 shape ``(len(chunks), dim)`` 的数值矩阵，
    入库时按行做 L2 归一化，以余弦相似度（内积）排序。再次传入已有 ``chunk_id`` 为更新，
    不会增加条目。唯一键是 ``(doc_id, chunk_id)``：不同文档可以复用同一个局部
    ``chunk_id``，互不覆盖。批内出现重复的 ``(doc_id, chunk_id)``、维度不符、非有限值、
    零向量等情况抛 ``ValueError``，且不改变已有数据。
- ``query(vector, top_k, filters)``：``vector`` 为 shape ``(dim,)``，``top_k`` 必须为正整数；
    返回按 ``(-score, doc_id, chunk_id)`` 稳定排序的最多 ``top_k`` 条。``filters`` 是 metadata 的
    精确等值匹配，多个键为 AND；未出现的键不匹配。空库或过滤后无匹配返回 ``[]``。
- ``delete(doc_id)``：删除该文档的全部 chunk；文档不存在时为空操作。``count()`` 返回条目数。
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .errors import RAGError
from .types import Chunk, ScoredChunk


class VectorStore(Protocol):
    dim: int

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def query(
        self,
        vector: np.ndarray,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]: ...
    def delete(self, doc_id: str) -> None: ...
    def count(self) -> int: ...


# --------------------------------------------------------------------- 校验与公共工具
def _validate_dim(dim: int) -> int:
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim <= 0:
        raise ValueError("dim 必须为正整数")
    return int(dim)


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k <= 0:
        raise ValueError("top_k 必须为正整数")
    return int(top_k)


def _normalize_matrix(vectors: np.ndarray, rows: int, dim: int) -> np.ndarray:
    """校验向量矩阵并按行 L2 归一化为 float32 连续数组。"""
    try:
        arr = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("vectors 必须是可转换为 float32 的数值矩阵") from exc

    if arr.ndim != 2:
        raise ValueError(f"vectors 必须是二维矩阵，实际为 {arr.ndim} 维")
    if arr.shape[0] != rows:
        raise ValueError(f"chunks 与 vectors 数量不一致: {rows} != {arr.shape[0]}")
    if arr.shape[1] != dim:
        raise ValueError(f"vectors 维度应为 {dim}，实际为 {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vectors 不能包含 NaN 或 Inf")

    norms = np.linalg.norm(arr.astype(np.float64, copy=False), axis=1)
    if np.any(norms == 0):
        raise ValueError("vectors 不能包含零向量")
    normalized = arr / norms[:, None]
    return np.ascontiguousarray(normalized, dtype=np.float32)


def _normalize_vector(vector: np.ndarray, dim: int) -> np.ndarray:
    """校验单条查询向量并归一化为 float32 一维数组。"""
    try:
        arr = np.asarray(vector, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("查询向量必须是可转换为 float32 的一维数值数组") from exc

    if arr.ndim != 1:
        raise ValueError(f"查询向量必须是一维 (dim,)，实际为 {arr.ndim} 维")
    if arr.shape[0] != dim:
        raise ValueError(f"查询向量维度应为 {dim}，实际为 {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("查询向量不能包含 NaN 或 Inf")
    norm = float(np.linalg.norm(arr.astype(np.float64, copy=False)))
    if norm == 0:
        raise ValueError("查询向量不能为零向量")
    return np.ascontiguousarray(arr / norm, dtype=np.float32)


def _prepare_upsert_vectors(
    chunks: list[Chunk], vectors: np.ndarray, dim: int
) -> np.ndarray | None:
    """空 upsert 返回 None；非空则返回校验并归一化后的矩阵。"""
    if not chunks:
        try:
            arr = np.asarray(vectors)
        except (TypeError, ValueError) as exc:
            raise ValueError("chunks 为空时 vectors 也必须为空") from exc
        if arr.size != 0:
            raise ValueError("chunks 为空时 vectors 也必须为空")
        return None
    return _normalize_matrix(vectors, len(chunks), dim)


def _check_unique_chunk_keys(chunks: list[Chunk]) -> None:
    keys = [(chunk.doc_id, chunk.chunk_id) for chunk in chunks]
    if len(set(keys)) != len(keys):
        raise ValueError("同一批次不能包含重复的 (doc_id, chunk_id)")


def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
    # 键必须存在且值相等；不能把“缺 page”当成 page=None
    return all(key in metadata and metadata[key] == value for key, value in filters.items())


# --------------------------------------------------------------------- Faiss 内存实现
class FaissVectorStore:
    """Faiss 内存向量库：IndexIDMap(IndexFlatIP)，以 (doc_id, chunk_id) 作为唯一键。"""

    dim = 512
    INDEX_FILE = "index.faiss"
    SIDECAR_FILE = "sidecar.json"

    def __init__(self, dim: int = 512) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise RAGError("缺少 faiss，无法创建 FaissVectorStore") from exc

        self._faiss = faiss
        self.dim = _validate_dim(dim)
        # IndexFlatIP 先对输入做归一化，内积等价于余弦相似度
        base_idx = faiss.IndexFlatIP(self.dim)
        self.index = faiss.IndexIDMap(base_idx)  # 带自定义 int64 id 的包装索引

        self.chunk_key_to_int: dict[tuple[str, str], int] = {}
        self.id_to_chunk: dict[int, Chunk] = {}
        self.doc_id_to_ints: dict[str, set[int]] = {}
        # 0 是合法自定义 id；faiss 返回槽位不足时填充 -1，查询时跳过
        self._next_id = 0

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """向量入库；同 (doc_id, chunk_id) 更新，验证失败时不修改任何状态。"""
        chunks = list(chunks)
        matrix = _prepare_upsert_vectors(chunks, vectors, self.dim)
        if matrix is None:
            return
        _check_unique_chunk_keys(chunks)

        # 先在局部变量里分配，全部验证通过并成功 add 后才提交状态
        next_id = self._next_id
        plans: list[tuple[Chunk, int]] = []
        for chunk in chunks:
            int_id = self.chunk_key_to_int.get((chunk.doc_id, chunk.chunk_id))
            if int_id is None:
                int_id = next_id
                next_id += 1
            plans.append((chunk, int_id))

        int_ids = np.array([int_id for _, int_id in plans], dtype=np.int64)
        existing_ids = np.array(
            [int_id for _, int_id in plans if int_id in self.id_to_chunk],
            dtype=np.int64,
        )
        if existing_ids.size:
            self.index.remove_ids(existing_ids)

        self.index.add_with_ids(
            np.ascontiguousarray(matrix, dtype=np.float32),
            int_ids,
        )

        # 索引写入成功，提交字典和 id 计数器
        self._next_id = next_id
        for chunk, int_id in plans:
            self.chunk_key_to_int[(chunk.doc_id, chunk.chunk_id)] = int_id
            self.id_to_chunk[int_id] = chunk
            self.doc_id_to_ints.setdefault(chunk.doc_id, set()).add(int_id)

    def query(
        self,
        vector: np.ndarray,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """检索与查询向量最相似的至多 top_k 个 chunk（可选 metadata 等值过滤）。"""
        top_k = _validate_top_k(top_k)
        q = _normalize_vector(vector, self.dim)
        total = int(self.index.ntotal)
        if total == 0:
            return []

        # Flat 索引本身是线性扫描；全量取回后再过滤，保证过滤条件不会漏召回
        scores, ids = self.index.search(q.reshape(1, -1), total)

        results: list[ScoredChunk] = []
        for score, int_id in zip(scores[0], ids[0]):
            if int_id == -1:
                continue
            chunk = self.id_to_chunk.get(int(int_id))
            if chunk is None:
                continue
            if filters and not _matches_filters(chunk.metadata, filters):
                continue
            results.append(ScoredChunk(chunk, float(score)))

        results.sort(
            key=lambda item: (-item.score, item.chunk.doc_id, item.chunk.chunk_id)
        )
        return results[:top_k]

    def delete(self, doc_id: str) -> None:
        """按文档 id 删除它的全部 chunk；文档不存在时为空操作。"""
        int_ids = self.doc_id_to_ints.pop(doc_id, set())
        if not int_ids:
            return

        faiss_ids = np.array(sorted(int_ids), dtype=np.int64)
        self.index.remove_ids(faiss_ids)

        for int_id in int_ids:
            chunk = self.id_to_chunk.pop(int_id, None)
            if chunk is not None:
                self.chunk_key_to_int.pop((chunk.doc_id, chunk.chunk_id), None)

    def count(self) -> int:
        return int(self.index.ntotal)

    # ------------------------------------------------------------ 持久化
    def save(self, directory: str) -> None:
        """把向量库落盘到 ``directory``。

        产出两个文件：``index.faiss``（向量本体）与 ``sidecar.json``（int_id 与
        chunk 的映射、``next_id`` 计数器）。两者都先写临时文件再 ``os.replace``，
        保证读者不会看到写了一半的索引。
        """
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        tmp_index = target / (self.INDEX_FILE + ".tmp")
        self._faiss.write_index(self.index, str(tmp_index))
        os.replace(tmp_index, target / self.INDEX_FILE)

        payload = {
            "dim": self.dim,
            "next_id": self._next_id,
            "chunks": [
                {
                    "int_id": int(int_id),
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "text": chunk.text,
                    "metadata": dict(chunk.metadata),
                }
                for int_id, chunk in sorted(self.id_to_chunk.items())
            ],
        }
        tmp_sidecar = target / (self.SIDECAR_FILE + ".tmp")
        tmp_sidecar.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_sidecar, target / self.SIDECAR_FILE)

    @classmethod
    def load(cls, directory: str) -> "FaissVectorStore":
        """从 ``directory`` 恢复一个向量库。"""
        source = Path(directory)
        index_path = source / cls.INDEX_FILE
        sidecar_path = source / cls.SIDECAR_FILE
        if not index_path.is_file():
            raise RAGError(f"Faiss 索引文件不存在: {index_path}")
        if not sidecar_path.is_file():
            raise RAGError(f"Faiss 索引缺少映射文件: {sidecar_path}")

        try:
            import faiss
        except ImportError as exc:
            raise RAGError("缺少 faiss，无法加载 FaissVectorStore") from exc

        try:
            payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RAGError(f"Faiss 映射文件无法解析: {sidecar_path}: {exc}") from exc

        index = faiss.read_index(str(index_path))

        # 绕过 __init__：faiss 索引已从磁盘读入，无需再次创建
        store = cls.__new__(cls)
        store._faiss = faiss
        store.dim = int(index.d)
        store.index = index
        store.chunk_key_to_int = {}
        store.id_to_chunk = {}
        store.doc_id_to_ints = {}
        store._next_id = int(payload.get("next_id", 0))

        for item in payload.get("chunks", []):
            int_id = int(item["int_id"])
            chunk = Chunk(
                chunk_id=item["chunk_id"],
                doc_id=item["doc_id"],
                text=item.get("text", ""),
                metadata=dict(item.get("metadata") or {}),
            )
            store.chunk_key_to_int[(chunk.doc_id, chunk.chunk_id)] = int_id
            store.id_to_chunk[int_id] = chunk
            store.doc_id_to_ints.setdefault(chunk.doc_id, set()).add(int_id)

        if int(index.ntotal) != len(store.id_to_chunk):
            raise RAGError(
                f"Faiss 索引条数({int(index.ntotal)})与映射条数({len(store.id_to_chunk)})不一致: {source}"
            )
        return store


# --------------------------------------------------------------------- ChromaDB 持久化实现
class ChromaDBVectorStore:
    """基于 ChromaDB 的持久化向量存储（cosine 距离，返回 similarity = 1 - distance）。"""

    dim: int = 512
    _METADATA_JSON_KEY = "_rag_metadata_json"

    def __init__(
        self,
        collection_name: str = "rag_chunks",
        dim: int = 512,
        persist_path: str = "./db/chroma_db",
    ) -> None:
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as exc:
            raise RAGError("缺少 chromadb，无法创建 ChromaDBVectorStore") from exc

        self.dim = _validate_dim(dim)
        self.collection_name = collection_name
        self.persist_path = str(persist_path)

        try:
            self.client = chromadb.PersistentClient(
                path=self.persist_path,
                settings=Settings(anonymized_telemetry=False),
            )
            # hnsw:space=cosine，配合归一化向量；不设时 Chroma 默认 l2
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise RAGError(f"连接 ChromaDB 失败: {exc}") from exc

    @classmethod
    def _to_chroma_metadata(cls, chunk: Chunk) -> dict[str, str | int | float | bool]:
        """构造 Chroma 顶层 metadata，并用内部 JSON 字段保留含 None 的完整元数据。"""
        clean: dict[str, str | int | float | bool] = {}
        for key, value in chunk.metadata.items():
            if value is None:
                continue  # Chroma 会静默丢弃 None，改由内部 JSON 恢复
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"metadata 字段 {key!r} 不能为 NaN 或 Inf")
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(
                    f"Chroma metadata 字段 {key!r} 的值类型不支持: {type(value).__name__}"
                )
            clean[key] = value
        clean["chunk_id"] = chunk.chunk_id
        clean["doc_id"] = chunk.doc_id
        # json.dumps 支持 None，且这里已限制原始 metadata 为标量
        clean[cls._METADATA_JSON_KEY] = json.dumps(
            dict(chunk.metadata), ensure_ascii=False
        )
        return clean

    @classmethod
    def _metadata_from_chroma(cls, metadata: dict[str, Any]) -> dict[str, Any]:
        """优先从内部 JSON 还原原始 metadata（保留 None 键），兼容旧数据回退。"""
        raw = metadata.get(cls._METADATA_JSON_KEY)
        if isinstance(raw, str):
            try:
                loaded = json.loads(raw)
            except json.JSONDecodeError:
                loaded = None
            if isinstance(loaded, dict):
                return loaded
        return {
            key: value
            for key, value in metadata.items()
            if key not in ("chunk_id", "doc_id", cls._METADATA_JSON_KEY)
        }

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """向量入库；同 (doc_id, chunk_id) 更新，验证失败时不修改任何状态。"""
        chunks = list(chunks)
        matrix = _prepare_upsert_vectors(chunks, vectors, self.dim)
        if matrix is None:
            return
        _check_unique_chunk_keys(chunks)
        metadatas = [self._to_chroma_metadata(chunk) for chunk in chunks]

        try:
            self.collection.upsert(
                # Chroma 只接受字符串 id；JSON 数组编码不会因分隔符出现在 id 中而碰撞
                ids=[
                    json.dumps(
                        [chunk.doc_id, chunk.chunk_id],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    for chunk in chunks
                ],
                embeddings=matrix.tolist(),  # Chroma 接收 list[list[float]]
                documents=[chunk.text for chunk in chunks],
                metadatas=metadatas,
            )
        except Exception as exc:
            raise RAGError(f"ChromaDB upsert 失败: {exc}") from exc

    @staticmethod
    def _is_native_filter_value(value: Any) -> bool:
        """Chroma where 能原生表达的非 None 标量。"""
        if isinstance(value, bool):
            return True
        if isinstance(value, str):
            return True
        if isinstance(value, int):
            return True
        if isinstance(value, float):
            return math.isfinite(value)
        return False

    def query(
        self,
        vector: np.ndarray,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """检索与查询向量最相似的至多 top_k 个 chunk（可选 metadata 等值过滤）。"""
        top_k = _validate_top_k(top_k)
        q = _normalize_vector(vector, self.dim)
        total = self.count()
        if total == 0:
            return []

        filters = filters or {}
        # Chroma 的 where 不能表达 None；这类过滤改为取回候选后在 Python 中精确过滤
        use_native_where = all(self._is_native_filter_value(v) for v in filters.values())
        where: dict[str, Any] | None = None
        if filters and use_native_where:
            if len(filters) == 1:
                key, value = next(iter(filters.items()))
                where = {key: value}
            else:
                where = {"$and": [{key: value} for key, value in filters.items()]}

        try:
            if use_native_where:
                kwargs: dict[str, Any] = {
                    "query_embeddings": [q.tolist()],
                    "n_results": min(top_k, total),
                }
                if where is not None:
                    kwargs["where"] = where
                raw = self.collection.query(**kwargs)
            else:
                # 全量取回保证排序后过滤不会漏掉真正的匹配
                raw = self.collection.query(
                    query_embeddings=[q.tolist()],
                    n_results=total,
                )
        except Exception as exc:
            raise RAGError(f"ChromaDB query 失败: {exc}") from exc

        documents = (raw.get("documents") or [[]])[0] or []
        distances = (raw.get("distances") or [[]])[0] or []
        metadatas = (raw.get("metadatas") or [[]])[0] or []

        results: list[ScoredChunk] = []
        for text, distance, metadata in zip(documents, distances, metadatas):
            if not isinstance(metadata, dict):
                raise RAGError("ChromaDB 返回的 chunk 缺少 metadata")
            chunk_id = metadata.get("chunk_id")
            doc_id = metadata.get("doc_id")
            if not isinstance(chunk_id, str) or not isinstance(doc_id, str):
                raise RAGError("ChromaDB 返回的 metadata 缺少 chunk_id/doc_id")

            chunk_metadata = self._metadata_from_chroma(metadata)
            if filters and not use_native_where and not _matches_filters(chunk_metadata, filters):
                continue
            chunk = Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                text=text,
                metadata=chunk_metadata,
            )
            results.append(ScoredChunk(chunk, float(1.0 - float(distance))))

        results.sort(
            key=lambda item: (-item.score, item.chunk.doc_id, item.chunk.chunk_id)
        )
        return results[:top_k]

    def delete(self, doc_id: str) -> None:
        """按 doc_id metadata 删除文档的全部 chunk；文档不存在时为空操作。"""
        try:
            self.collection.delete(where={"doc_id": doc_id})
        except Exception as exc:
            raise RAGError(f"ChromaDB delete 失败: {exc}") from exc

    def count(self) -> int:
        return int(self.collection.count())


__all__ = ["VectorStore", "FaissVectorStore", "ChromaDBVectorStore"]
__version__ = "0.0.1"
__author__ = "tmt"
__license__ = "MIT"
__title__ = "VectorStore"
