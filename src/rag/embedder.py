"""
Embedder 文档向量嵌入层。

约定：
- ``embed_documents(texts)`` 返回 shape ``(len(texts), dim)`` 的 L2 归一化 float32 数组；
    空列表返回 shape ``(0, dim)`` 的数组。
- ``embed_query(text)`` 返回 shape ``(dim,)`` 的 L2 归一化 float32 数组。
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

# 必须在导入 sentence_transformers / huggingface_hub 之前设置，否则本地缓存模型
# 会在联网检查上卡住。默认离线，仍允许调用方在导入前显式设为 "0" 覆盖。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

from .errors import RAGError

DEFAULT_BGE_MODEL = "BAAI/bge-small-zh-v1.5"
BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


# --------------------------------------------------------------------- 协议
class Embedder(Protocol):
    model_name: str
    dim: int    # 向量化模型输出的维度

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


# --------------------------------------------------------------------- 真正使用的向量模型
class BgeEmbedder:
    """BAAI/bge-small-zh-v1.5 本地嵌入模型（默认离线加载）。"""

    model_name = DEFAULT_BGE_MODEL
    dim = 512   # 默认模型的输出维度；实例化后会以模型实际输出为准

    def __init__(self, model_name: str = DEFAULT_BGE_MODEL, device: str = "cpu") -> None:
        # 延迟导入：仅在真正使用 BGE 时才加载 torch / sentence_transformers
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RAGError(f"缺少 sentence-transformers，无法加载 {model_name}") from exc

        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name, device=device)
        except Exception as exc:
            raise RAGError(f"加载嵌入模型失败: {model_name}: {exc}") from exc

        get_dim = getattr(self.model, "get_embedding_dimension", None)
        if get_dim is None:
            get_dim = self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())

    def _encode(self, texts: list[str] | str) -> np.ndarray:
        try:
            vecs = self.model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=32,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RAGError(f"文本向量化失败: {exc}") from exc
        return np.asarray(vecs, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """将每个文档 chunk 编码成 L2 归一化的 float32 向量。

        Args:
            texts: 每个 Chunk 的文本内容。

        Returns:
            shape 为 ``(len(texts), dim)`` 的 float32 数组；空输入为 ``(0, dim)``。
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        vecs = self._encode(list(texts))
        if vecs.shape != (len(texts), self.dim):
            raise RAGError(
                f"嵌入模型输出形状异常: 期望 {(len(texts), self.dim)}，实际 {vecs.shape}"
            )
        return np.ascontiguousarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """将单条查询编码为归一化的一维向量。

        BGE 中文检索需要在查询侧追加指令前缀，文档侧不加。
        """
        vecs = self._encode(BGE_QUERY_PREFIX + text)
        if vecs.shape != (self.dim,):
            raise RAGError(f"查询向量形状异常: 期望 {(self.dim,)}，实际 {vecs.shape}")
        return np.ascontiguousarray(vecs, dtype=np.float32)


# --------------------------------------------------------------------- 确定性轻量嵌入
class HashEmbedder:
    """基于 token SHA-256 投影的确定性嵌入，不需要网络或模型文件。

    仅用于测试、离线冒烟和可复现基线；它不提供语义相似度质量保证。
    同一文本在不同实例、不同进程中生成的向量完全一致。
    """

    model_name = "hash"
    _TOKEN_PATTERN = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim 必须为正整数")
        self.dim = int(dim)

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in self._TOKEN_PATTERN.findall(text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[index] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.astype(np.float32, copy=False)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._embed_one(text) for text in texts]).astype(np.float32, copy=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)


# --------------------------------------------------------------------- 付费实现占位
class OpenAIEmbedder:
    """OpenAI 嵌入接口占位；当前项目不使用付费实现。"""

    model_name = "text-embedding-3-small"
    dim = 1536

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError("OpenAIEmbedder 仅为占位，当前未实现")

    def embed_query(self, text: str) -> np.ndarray:
        raise NotImplementedError("OpenAIEmbedder 仅为占位，当前未实现")


__all__ = ["Embedder", "BgeEmbedder", "HashEmbedder", "OpenAIEmbedder"]
__version__ = "0.0.1"
__author__ = "tmt"
__license__ = "MIT"
__title__ = "embedder"
