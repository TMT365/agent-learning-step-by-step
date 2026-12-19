"""Embedder 与 VectorStore 的契约测试（Faiss / Chroma 双后端共用一套用例）。"""
import math

import numpy as np
import pytest

from src.rag.embedder import BgeEmbedder, HashEmbedder, OpenAIEmbedder
from src.rag.store import ChromaDBVectorStore, FaissVectorStore
from src.rag.types import Chunk


DIM = 4
STORE_DIM = 4


def basis(i: int, dim: int = DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[i] = 1.0
    return vec


def make_chunk(
    chunk_id: str,
    doc_id: str,
    text: str = "",
    metadata: dict | None = None,
) -> Chunk:
    if metadata is None:
        metadata = {"index": 0, "section": "A", "page": None, "oversize": False}
    return Chunk(chunk_id=chunk_id, doc_id=doc_id, text=text or chunk_id, metadata=metadata)


@pytest.fixture(params=["faiss", "chroma"])
def store(request, tmp_path):
    if request.param == "faiss":
        return FaissVectorStore(dim=STORE_DIM)
    return ChromaDBVectorStore(
        collection_name="test_rag_chunks",
        dim=STORE_DIM,
        persist_path=str(tmp_path / "chroma"),
    )


# --------------------------------------------------------------------- HashEmbedder
def test_hash_embedder_deterministic_normalized_shapes_and_empty_input():
    e1 = HashEmbedder(dim=64)
    e2 = HashEmbedder(dim=64)
    docs = ["你好，世界", "hello world 123", "你好，世界"]

    a = e1.embed_documents(docs)
    b = e2.embed_documents(docs)

    assert a.dtype == np.float32
    assert a.shape == (3, 64)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-5)
    np.testing.assert_array_equal(a[0], a[2])
    assert not np.allclose(a[0], a[1])

    q = e1.embed_query("你好，世界")
    assert q.dtype == np.float32
    assert q.shape == (64,)
    assert math.isclose(float(np.linalg.norm(q)), 1.0, rel_tol=1e-5)
    np.testing.assert_array_equal(q, a[0])

    empty = e1.embed_documents([])
    assert empty.shape == (0, 64)
    assert empty.dtype == np.float32

    zero = e1.embed_query("")
    assert zero.shape == (64,)
    assert np.all(zero == 0)
    assert np.all(np.isfinite(zero))


def test_hash_embedder_rejects_non_positive_dim():
    with pytest.raises(ValueError):
        HashEmbedder(dim=0)
    with pytest.raises(ValueError):
        HashEmbedder(dim=-3)


def test_openai_embedder_is_explicit_placeholder():
    e = OpenAIEmbedder()
    with pytest.raises(NotImplementedError):
        e.embed_documents(["hello"])
    with pytest.raises(NotImplementedError):
        e.embed_query("hello")


# --------------------------------------------------------------------- BgeEmbedder
def test_bge_embedder_offline_contract():
    e = BgeEmbedder()
    assert e.dim == 512
    assert e.model_name == "BAAI/bge-small-zh-v1.5"

    vecs = e.embed_documents(["人工智能正在改变世界。", "今天天气不错。"])
    assert vecs.dtype == np.float32
    assert vecs.shape == (2, 512)
    assert np.all(np.isfinite(vecs))
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, rtol=1e-4)

    q = e.embed_query("人工智能")
    assert q.dtype == np.float32
    assert q.shape == (512,)
    assert np.all(np.isfinite(q))
    assert math.isclose(float(np.linalg.norm(q)), 1.0, rel_tol=1e-4)

    empty = e.embed_documents([])
    assert empty.shape == (0, 512)
    assert empty.dtype == np.float32


# --------------------------------------------------------------------- 双后端公共契约
def test_empty_store_contract(store):
    assert store.count() == 0
    assert store.query(basis(0), 3) == []

    store.delete("missing-doc")  # 空操作，不抛异常
    store.upsert([], [])
    store.upsert([], np.zeros((0, STORE_DIM), dtype=np.float32))
    assert store.count() == 0

    with pytest.raises(ValueError):
        store.upsert([], np.ones((1, STORE_DIM), dtype=np.float32))
    assert store.count() == 0


def test_query_argument_validation(store):
    for bad_top_k in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            store.query(basis(0), bad_top_k)

    with pytest.raises(ValueError):
        store.query(np.ones((STORE_DIM - 1,), dtype=np.float32), 1)
    with pytest.raises(ValueError):
        store.query(np.ones((2, STORE_DIM), dtype=np.float32), 1)
    with pytest.raises(ValueError):
        store.query(np.zeros((STORE_DIM,), dtype=np.float32), 1)
    with pytest.raises(ValueError):
        store.query(np.array([np.nan, 0, 0, 0], dtype=np.float32), 1)
    with pytest.raises(ValueError):
        store.query(np.array([np.inf, 0, 0, 0], dtype=np.float32), 1)


def test_upsert_query_ranking_top_k_scores_and_metadata_roundtrip(store):
    metadata = {
        "index": 0,
        "section": "A",
        "page": None,
        "oversize": False,
        "weight": 1.5,
        "source": "repo/doc.md",
    }
    chunks = [
        make_chunk("d1::0", "d1", "zero", metadata),
        make_chunk("d1::1", "d1", "one", {"index": 1, "section": "A", "page": 1}),
        make_chunk("d2::0", "d2", "two", {"index": 0, "section": "B", "page": 2}),
        make_chunk("d2::1", "d2", "three", {"index": 1, "section": "B", "page": 3}),
    ]
    # 用非 0/1 的归一化正交向量，避免向量被错误转成 int 后恰好仍保留原值
    v0 = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([-0.8, 0.6, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 0.0, 0.6, 0.8], dtype=np.float32)
    v3 = np.array([0.0, 0.0, -0.8, 0.6], dtype=np.float32)
    vectors = np.stack([v0, v1, v2, v3])
    store.upsert(chunks, vectors)
    assert store.count() == 4

    res = store.query(v0 * 10, 2)
    assert len(res) == 2
    assert all(isinstance(item.score, float) for item in res)
    assert res[0].chunk.chunk_id == "d1::0"
    assert res[0].chunk.doc_id == "d1"
    assert res[0].chunk.text == "zero"
    assert res[0].chunk.metadata == metadata
    assert "chunk_id" not in res[0].chunk.metadata
    assert "doc_id" not in res[0].chunk.metadata
    assert res[0].score == pytest.approx(1.0, abs=1e-4)
    assert res[0].score > res[1].score
    assert res[1].score == pytest.approx(0.0, abs=1e-4)

    # 未归一化的查询向量也按余弦相似度处理，且 top_k > count 时只返回已有条目
    res_all = store.query(v3 * 10, 10)
    assert len(res_all) == 4
    assert all(isinstance(item.score, float) for item in res_all)
    assert res_all[0].chunk.chunk_id == "d2::1"
    assert res_all[0].score == pytest.approx(1.0, abs=1e-4)
    assert [item.score for item in res_all] == sorted(
        (item.score for item in res_all), reverse=True
    )


def test_update_existing_chunk_does_not_duplicate(store):
    old = make_chunk("d1::0", "d1", "旧内容", {"index": 0, "section": "A", "page": 1})
    new = make_chunk("d1::0", "d1", "新内容", {"index": 0, "section": "B", "page": None})
    store.upsert([old], np.stack([basis(0)]))
    store.upsert([new], np.stack([basis(1)]))

    assert store.count() == 1
    res = store.query(basis(1), 10)
    assert len(res) == 1
    assert res[0].chunk.chunk_id == "d1::0"
    assert res[0].chunk.text == "新内容"
    assert res[0].chunk.metadata == new.metadata
    assert res[0].score == pytest.approx(1.0, abs=1e-4)
    assert store.query(basis(0), 10)[0].chunk.text == "新内容"


def test_delete_by_doc_removes_only_target_document(store):
    chunks = [
        make_chunk("d1::0", "d1"),
        make_chunk("d1::1", "d1"),
        make_chunk("d2::0", "d2"),
        make_chunk("d2::1", "d2"),
    ]
    store.upsert(chunks, np.stack([basis(0), basis(1), basis(2), basis(3)]))
    assert store.count() == 4

    store.delete("d1")
    assert store.count() == 2
    remaining = store.query(basis(0), 10)
    assert len(remaining) == 2
    assert {item.chunk.doc_id for item in remaining} == {"d2"}
    assert {item.chunk.chunk_id for item in remaining} == {"d2::0", "d2::1"}

    store.delete("d1")  # 幂等
    store.delete("does-not-exist")
    assert store.count() == 2

    store.delete("d2")
    assert store.count() == 0
    assert store.query(basis(2), 3) == []


def test_filter_single_multi_and_none_with_top_k(store):
    chunks: list[Chunk] = []
    vectors: list[np.ndarray] = []

    # 大量高分但不匹配的 chunk 排在前列，用于抓“只取前 top_k*5 导致漏召回”的回归
    for i in range(12):
        chunks.append(
            make_chunk(
                f"noise::{i}",
                "noise",
                f"噪声 {i}",
                {"index": i, "section": "B", "group": "noise", "page": i},
            )
        )
        vectors.append(np.array([0.99, 0.1, 0.0, 0.0], dtype=np.float32))

    # 匹配项的分数低于上面的噪声项；m2 > m3 > m1
    chunks.extend(
        [
            make_chunk("a::0", "doc-a", "m1", {"index": 0, "section": "A", "group": "core", "page": None}),
            make_chunk("a::1", "doc-a", "m2", {"index": 1, "section": "A", "group": "other", "page": None}),
            make_chunk("b::0", "doc-b", "m3", {"index": 0, "section": "A", "group": "core", "page": 3}),
        ]
    )
    vectors.extend(
        [
            np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
            np.array([0.8, 0.4, 0.4, 0.2], dtype=np.float32),
            np.array([0.7, 0.5, 0.4, 0.3], dtype=np.float32),
        ]
    )

    store.upsert(chunks, np.stack(vectors))
    assert store.count() == 15

    # 单字段过滤：只取 1 条时必须来自过滤后集合，且是最高分的 m2
    res = store.query(basis(0), 1, filters={"section": "A"})
    assert [item.chunk.chunk_id for item in res] == ["a::1"]

    # 多字段 AND 过滤
    res = store.query(basis(0), 1, filters={"section": "A", "group": "core"})
    assert [item.chunk.chunk_id for item in res] == ["b::0"]

    res = store.query(basis(0), 10, filters={"section": "A"})
    assert len(res) == 3
    assert {item.chunk.chunk_id for item in res} == {"a::0", "a::1", "b::0"}
    assert all(item.chunk.metadata["section"] == "A" for item in res)
    assert [item.score for item in res] == sorted((item.score for item in res), reverse=True)

    res = store.query(basis(0), 3, filters={"section": "B"})
    assert len(res) == 3
    assert all(item.chunk.metadata["section"] == "B" for item in res)

    assert store.query(basis(0), 5, filters={"section": "不存在"}) == []
    assert store.query(basis(0), 5, filters={"missing_key": "x"}) == []
    assert store.query(basis(0), 5, filters={"missing_key": None}) == []

    # None 过滤只在键存在且值为 None 时匹配（a::0 / a::1 的 page=None）
    res = store.query(basis(0), 10, filters={"section": "A", "page": None})
    assert {item.chunk.chunk_id for item in res} == {"a::0", "a::1"}
    assert all(item.chunk.metadata["page"] is None for item in res)

    # 空 filters 等价于不过滤
    assert len(store.query(basis(0), 15, filters={})) == 15


def test_failed_upsert_is_atomic_for_both_backends(store):
    original = make_chunk("d1::0", "d1", "原始内容", {"index": 0, "section": "A", "page": None})
    store.upsert([original], np.stack([basis(0)]))
    assert store.count() == 1

    bad_batches = [
        # 行数不一致
        (
            [original, make_chunk("d1::1", "d1", "新内容")],
            np.stack([basis(0)]),
        ),
        # 维度不一致
        (
            [make_chunk("bad::0", "bad")],
            np.ones((1, STORE_DIM - 1), dtype=np.float32),
        ),
        # NaN
        (
            [make_chunk("bad::0", "bad")],
            np.array([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float32),
        ),
        # Inf
        (
            [make_chunk("bad::0", "bad")],
            np.array([[np.inf, 0.0, 0.0, 0.0]], dtype=np.float32),
        ),
        # 零向量（即使行数、维度都正确，且批中夹带了一个已存在的 chunk）
        (
            [original, make_chunk("bad::0", "bad")],
            np.stack([basis(0), np.zeros(STORE_DIM, dtype=np.float32)]),
        ),
        # 批内重复 chunk_id
        (
            [make_chunk("dup::0", "dup"), make_chunk("dup::0", "dup")],
            np.stack([basis(1), basis(2)]),
        ),
    ]

    for chunks, vectors in bad_batches:
        with pytest.raises(ValueError):
            store.upsert(chunks, vectors)
        assert store.count() == 1
        if isinstance(store, FaissVectorStore):
            assert store.chunk_key_to_int == {("d1", "d1::0"): 0}
            assert set(store.id_to_chunk) == {0}
            assert store.doc_id_to_ints == {"d1": {0}}
            assert store._next_id == 1

    res = store.query(basis(0), 10)
    assert len(res) == 1
    assert res[0].chunk.chunk_id == "d1::0"
    assert res[0].chunk.text == "原始内容"
    assert res[0].chunk.metadata == original.metadata
    assert res[0].score == pytest.approx(1.0, abs=1e-4)

    # 失败批次没有消耗 Faiss 的 id；下一次全新 upsert 正常拿到下一个连续 id
    if isinstance(store, FaissVectorStore):
        fresh = make_chunk("fresh::0", "fresh", "新入库")
        store.upsert([fresh], np.stack([basis(1)]))
        assert store.chunk_key_to_int[("fresh", "fresh::0")] == 1
        assert store._next_id == 2
        assert store.count() == 2


# --------------------------------------------------------------------- Faiss 专属
def test_faiss_id_assignment_only_advances_for_new_chunks():
    s = FaissVectorStore(dim=DIM)
    c0 = make_chunk("d1::0", "d1", "v1")
    s.upsert([c0], np.stack([basis(0)]))
    assert s.chunk_key_to_int == {("d1", "d1::0"): 0}
    assert s._next_id == 1

    c0_updated = make_chunk("d1::0", "d1", "v2")
    s.upsert([c0_updated], np.stack([basis(1)]))  # 更新不应消耗新 id
    assert s.chunk_key_to_int == {("d1", "d1::0"): 0}
    assert s._next_id == 1

    c1 = make_chunk("d2::0", "d2", "v3")
    s.upsert([c1], np.stack([basis(2)]))
    assert s.chunk_key_to_int == {("d1", "d1::0"): 0, ("d2", "d2::0"): 1}
    assert s._next_id == 2
    assert s.count() == 2


def test_faiss_scores_are_nonzero_and_ties_sort_by_chunk_id():
    s = FaissVectorStore(dim=DIM)
    chunks = [make_chunk("b::0", "b"), make_chunk("a::0", "a")]
    s.upsert(chunks, np.stack([basis(0), basis(0)]))

    res = s.query(np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32), 2)
    assert [item.chunk.chunk_id for item in res] == ["a::0", "b::0"]
    assert all(item.score == pytest.approx(1.0, abs=1e-5) for item in res)


def test_faiss_same_chunk_id_across_docs_does_not_overwrite():
    s = FaissVectorStore(dim=DIM)
    old = Chunk(chunk_id="c1", doc_id="old-doc", text="old", metadata={"section": "A"})
    new = Chunk(chunk_id="c1", doc_id="new-doc", text="new", metadata={"section": "B"})
    s.upsert([old], np.stack([basis(0)]))
    s.upsert([new], np.stack([basis(1)]))

    assert s.count() == 2
    assert s.chunk_key_to_int == {("old-doc", "c1"): 0, ("new-doc", "c1"): 1}
    assert s.doc_id_to_ints == {"old-doc": {0}, "new-doc": {1}}
    s.delete("old-doc")
    assert s.count() == 1
    assert s.query(basis(1), 1)[0].chunk == new

    s.delete("new-doc")
    assert s.count() == 0
    assert s.chunk_key_to_int == {}
    assert s.id_to_chunk == {}
    assert s.doc_id_to_ints == {}


# --------------------------------------------------------------------- 复合主键回归
def test_same_chunk_id_across_docs_does_not_overwrite(store):
    """不同文档复用同一个 chunk_id 时，按 (doc_id, chunk_id) 区分而不是互相覆盖。"""
    a = make_chunk("0", "doc-a", "apple", {"index": 0, "section": "A"})
    b = make_chunk("0", "doc-b", "banana", {"index": 0, "section": "B"})
    store.upsert([a], np.stack([basis(0)]))
    store.upsert([b], np.stack([basis(1)]))

    assert store.count() == 2
    result = store.query(basis(0), 10)
    assert {item.chunk.doc_id for item in result} == {"doc-a", "doc-b"}
    assert {item.chunk.chunk_id for item in result} == {"0"}

    store.delete("doc-a")
    assert store.count() == 1
    assert store.query(basis(0), 10)[0].chunk == b

    # 同一复合键内的更新仍然覆盖旧文本，不产生新条目
    b2 = make_chunk("0", "doc-b", "cherry", {"index": 0, "section": "B"})
    store.upsert([b2], np.stack([basis(1)]))
    assert store.count() == 1
    assert store.query(basis(1), 1)[0].chunk.text == "cherry"


# --------------------------------------------------------------------- Chroma 专属
def test_chroma_persists_chunks_and_metadata_across_reopen(tmp_path):
    path = str(tmp_path / "persistent_chroma")
    metadata = {"index": 0, "section": "", "page": None, "oversize": True}
    chunk = make_chunk("d1::0", "d1", "持久化内容", metadata)

    first = ChromaDBVectorStore(collection_name="test_rag_chunks", dim=DIM, persist_path=path)
    first.upsert([chunk], np.stack([basis(0)]))
    assert first.count() == 1

    second = ChromaDBVectorStore(collection_name="test_rag_chunks", dim=DIM, persist_path=path)
    assert second.count() == 1
    res = second.query(basis(0), 1, filters={"section": ""})
    assert len(res) == 1
    assert res[0].chunk.chunk_id == "d1::0"
    assert res[0].chunk.doc_id == "d1"
    assert res[0].chunk.text == "持久化内容"
    assert res[0].chunk.metadata == metadata
    assert res[0].score == pytest.approx(1.0, abs=1e-4)
