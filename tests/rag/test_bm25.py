"""BM25Index 的召回、排序、过滤、删除和异常边界测试。"""
import math
import pytest
import src.rag.bm25 as bm25_module
from src.rag.bm25 import BM25Index, tokenize
from src.rag.errors import RAGError
from src.rag.types import Chunk


def make_chunk(
    chunk_id: str,
    text: str,
    doc_id: str | None = None,
    metadata: dict | None = None,
) -> Chunk:
    if doc_id is None:
        doc_id = chunk_id.split("::")[0]
    if metadata is None:
        metadata = {"section": "A", "index": 0, "page": None}
    return Chunk(chunk_id=chunk_id, doc_id=doc_id, text=text, metadata=metadata)


# --------------------------------------------------------------------- 基础契约
def test_empty_index_and_top_k_validation():
    idx = BM25Index()

    assert idx.count() == 0
    assert idx.bm25 is None
    assert idx.search("苹果") == []
    assert idx.query("苹果", 3) == []

    idx.add([])
    idx.delete("missing-doc")
    assert idx.count() == 0
    assert idx.search("苹果", 3) == []

    for bad_top_k in (0, -1, True, 1.5, None):
        with pytest.raises(ValueError):
            idx.search("apple", bad_top_k)

    assert idx.search("", 3) == []
    assert idx.search("的 了 。", 3) == []


def test_tokenize_lowercases_and_filters_stopwords():
    assert tokenize("的 了 是 。") == []
    assert tokenize(None) == []

    tokens = tokenize("Apple 苹果")
    assert "apple" in tokens
    assert all(token == token.lower() for token in tokens)


def test_search_returns_raw_bm25_scores_ranked_and_limited():
    docs = [
        make_chunk("d0::0", "apple banana"),
        make_chunk("d1::0", "apple apple orange"),
        make_chunk("d2::0", "orange grape"),
        make_chunk("d3::0", "pear plum"),
        make_chunk("d4::0", "apple"),
    ]
    idx = BM25Index()
    idx.add(docs)
    assert idx.count() == 5

    # 只返回匹配 apple 的项，不返回零分文档
    full = idx.search("apple", 10)
    assert [item.chunk.chunk_id for item in full] == ["d1::0", "d4::0", "d0::0"]
    assert all(isinstance(item.score, float) for item in full)
    assert all(math.isfinite(item.score) and item.score > 0.0 for item in full)
    assert [item.score for item in full] == sorted(
        (item.score for item in full), reverse=True
    )

    # 返回原始 BM25 分数，且同一条结果的分数不会随 top_k 改变
    raw_scores = idx.bm25.get_scores(tokenize("apple"))
    top_pos = idx._activate_ids.index(idx.chunk_key_to_int[("d1", "d1::0")])
    assert full[0].score == pytest.approx(float(raw_scores[top_pos]), rel=1e-6)

    top1 = idx.search("apple", 1)
    top2 = idx.search("apple", 2)
    assert [item.chunk.chunk_id for item in top1] == ["d1::0"]
    assert [item.chunk.chunk_id for item in top2] == ["d1::0", "d4::0"]
    assert top1[0].score == pytest.approx(full[0].score, rel=1e-6)
    assert top2[0].score == pytest.approx(full[0].score, rel=1e-6)
    assert top2[1].score == pytest.approx(full[1].score, rel=1e-6)

    # top_k 大于命中数时只返回命中项；无命中返回 []
    assert len(idx.search("apple", 100)) == len(full)
    assert idx.search("durian", 5) == []
    assert idx.query("apple", 1) == top1


def test_equal_scores_sort_by_chunk_id():
    idx = BM25Index()
    idx.add(
        [
            make_chunk("z::0", "apple"),
            make_chunk("a::0", "apple"),
            make_chunk("m::0", "apple"),
        ]
    )

    result = idx.search("apple", 3)
    assert [item.chunk.chunk_id for item in result] == ["a::0", "m::0", "z::0"]
    assert result[0].score == pytest.approx(result[1].score)
    assert result[1].score == pytest.approx(result[2].score)
    assert result[0].score > 0.0


def test_chinese_exact_error_code_ranks_first_and_nonmatching_docs_are_excluded():
    docs = {
        "x0::0": "ERR-3021 启动失败",
        "x1::0": "ERR-3022 启动失败",
        "x2::0": "ERR 系列错误说明",
        "x3::0": "端口 3021 被占用",
        "x4::0": "苹果 香蕉 轮胎",
    }
    idx = BM25Index()
    idx.add(
        [make_chunk(chunk_id, text) for chunk_id, text in docs.items()]
    )

    result = idx.search("ERR-3021", 5)
    assert result[0].chunk.chunk_id == "x0::0"
    assert "x4::0" not in {item.chunk.chunk_id for item in result}
    assert all(item.score > 0.0 for item in result)
    assert [item.score for item in result] == sorted(
        (item.score for item in result), reverse=True
    )

    chinese = idx.search("苹果", 5)
    assert [item.chunk.chunk_id for item in chinese] == ["x4::0"]


# --------------------------------------------------------------------- 删除与更新
def test_delete_with_id_gaps_and_delete_all_then_reuse():
    idx = BM25Index()
    idx.add(
        [
            make_chunk("a::0", "apple banana"),
            make_chunk("b::0", "banana cherry"),
            make_chunk("c::0", "cherry date"),
        ]
    )
    assert idx._activate_ids == [0, 1, 2]

    # 删掉 id=0 后，剩余 BM25 语料位置从 0 开始，但真实 int_id 是 1、2
    idx.delete("a")
    assert idx.count() == 2
    assert idx._activate_ids == [1, 2]
    assert [item.chunk.chunk_id for item in idx.search("banana", 5)] == ["b::0"]
    assert {item.chunk.chunk_id for item in idx.search("cherry", 5)} == {"b::0", "c::0"}

    # 新加入的文档在删除后继续分配不冲突的新 id
    idx.add([make_chunk("d::0", "apple date")])
    assert idx._activate_ids == [1, 2, 3]
    assert idx.count() == 3
    assert [item.chunk.chunk_id for item in idx.search("apple", 5)] == ["d::0"]

    idx.delete("b")
    idx.delete("missing-doc")
    assert idx.count() == 2
    assert idx.search("banana", 5) == []

    idx.delete("c")
    idx.delete("d")
    assert idx.count() == 0
    assert idx.bm25 is None
    assert idx._activate_ids == []
    assert idx.search("apple", 5) == []

    # 删空后重新添加可以正常重建
    idx.add([make_chunk("e::0", "apple")])
    assert idx.count() == 1
    assert [item.chunk.chunk_id for item in idx.search("apple", 5)] == ["e::0"]


def test_chunks_with_no_effective_tokens_do_not_shift_scores():
    idx = BM25Index()
    idx.add(
        [
            make_chunk("stop::0", "的 了 。"),
            make_chunk("apple::0", "苹果 香蕉"),
            make_chunk("car::0", "苹果 汽车"),
        ]
    )
    assert idx.count() == 3
    assert idx._activate_ids == [1, 2]
    assert idx.bm25 is not None

    result = idx.search("苹果", 5)
    assert {item.chunk.chunk_id for item in result} == {"apple::0", "car::0"}
    assert "stop::0" not in {item.chunk.chunk_id for item in result}
    assert all(item.score > 0.0 for item in result)

    # 把有效 chunk 更新成全停用词后，不应触发 BM25 空语料构建异常
    idx.add([make_chunk("apple::0", "的 了")])
    assert idx.count() == 3
    assert idx._activate_ids == [2]
    assert [item.chunk.chunk_id for item in idx.search("苹果", 5)] == ["car::0"]

    idx.add([make_chunk("apple::0", "苹果")])
    assert [item.chunk.chunk_id for item in idx.search("苹果", 5)][0] == "apple::0"

    idx.delete("stop")
    idx.delete("apple")
    idx.delete("car")
    assert idx.count() == 0
    assert idx.bm25 is None


def test_update_same_doc_chunk_and_same_chunk_id_across_docs_are_separate():
    idx = BM25Index()
    original = make_chunk("d1::0", "apple banana", doc_id="d1")
    idx.add([original])
    assert idx.count() == 1
    assert [item.chunk.chunk_id for item in idx.search("apple", 3)] == ["d1::0"]

    updated = make_chunk("d1::0", "cherry date", doc_id="d1")
    idx.add([updated])
    assert idx.count() == 1
    assert idx.search("apple", 3) == []
    result = idx.search("cherry", 3)
    assert [item.chunk.chunk_id for item in result] == ["d1::0"]
    assert result[0].chunk.text == "cherry date"

    # 同一个 chunk_id 出现在新文档：复合键不同，两份同时保留
    moved = make_chunk("d1::0", "apple", doc_id="d2")
    idx.add([moved])
    assert idx.count() == 2
    assert idx.doc_id_to_ints == {"d1": {0}, "d2": {1}}
    assert [item.chunk.doc_id for item in idx.search("apple", 3)] == ["d2"]
    idx.delete("d1")
    assert idx.count() == 1
    assert [item.chunk.doc_id for item in idx.search("apple", 3)] == ["d2"]
    idx.delete("d2")
    assert idx.count() == 0
    assert idx.search("apple", 3) == []


def test_same_chunk_id_in_one_batch_for_different_docs_is_accepted():
    idx = BM25Index()
    idx.add(
        [
            make_chunk("0", "apple", doc_id="doc-a"),
            make_chunk("0", "apple", doc_id="doc-b"),
        ]
    )
    assert idx.count() == 2
    assert idx.chunk_key_to_int == {("doc-a", "0"): 0, ("doc-b", "0"): 1}
    assert {item.chunk.doc_id for item in idx.search("apple", 5)} == {"doc-a", "doc-b"}

    idx.delete("doc-a")
    assert idx.count() == 1
    assert [item.chunk.doc_id for item in idx.search("apple", 5)] == ["doc-b"]


# --------------------------------------------------------------------- 过滤
def test_metadata_filters_and_none_semantics():
    idx = BM25Index()
    idx.add(
        [
            make_chunk(
                "b::0", "apple apple apple",
                metadata={"section": "B", "page": 1, "tag": "x"},
            ),
            make_chunk(
                "b::1", "apple apple",
                metadata={"section": "B", "page": 2, "tag": "x"},
            ),
            make_chunk(
                "a::0", "apple",
                metadata={"section": "A", "page": None, "tag": "x"},
            ),
            make_chunk(
                "a::1", "apple orange",
                metadata={"section": "A", "page": 3, "tag": "y"},
            ),
        ]
    )

    # 不匹配的最高分文档排在前面，过滤后仍取到过滤集合内的最高分（不是先截断再过滤）
    top_a = idx.search("apple", 1, filters={"section": "A"})
    assert [item.chunk.chunk_id for item in top_a] == ["a::0"]
    assert top_a[0].score > 0.0

    result_a = idx.search("apple", 10, filters={"section": "A"})
    assert [item.chunk.chunk_id for item in result_a] == ["a::0", "a::1"]

    assert [
        item.chunk.chunk_id
        for item in idx.search("apple", 10, filters={"section": "A", "tag": "y"})
    ] == ["a::1"]
    assert [
        item.chunk.chunk_id
        for item in idx.search("apple", 10, filters={"section": "A", "page": None})
    ] == ["a::0"]

    assert idx.search("apple", 10, filters={"section": "不存在"}) == []
    assert idx.search("apple", 10, filters={"missing_key": None}) == []
    assert len(idx.search("apple", 10, filters={})) == 4


# --------------------------------------------------------------------- 失败边界
def test_duplicate_chunk_ids_in_one_batch_are_rejected_atomically():
    idx = BM25Index()
    original = make_chunk("d1::0", "apple")
    idx.add([original])
    assert idx._next_id == 1

    with pytest.raises(ValueError):
        idx.add(
            [
                make_chunk("d1::0", "orange"),  # 与已有 id 重复是更新，本身合法
                make_chunk("dup::0", "banana"),
                make_chunk("dup::0", "cherry"),
            ]
        )

    # 整批失败：已有内容、映射和 id 计数器都不变
    assert idx.count() == 1
    assert idx._next_id == 1
    assert idx.chunk_key_to_int == {("d1", "d1::0"): 0}
    assert idx.doc_id_to_ints == {"d1": {0}}
    assert [item.chunk.chunk_id for item in idx.search("apple", 3)] == ["d1::0"]
    assert idx.search("orange", 3) == []
    assert idx.search("banana", 3) == []
    assert idx.search("cherry", 3) == []


def test_failed_add_from_tokenize_or_build_keeps_previous_index_intact(monkeypatch):
    idx = BM25Index()
    original = make_chunk("d1::0", "apple")
    idx.add([original])
    old_bm25 = idx.bm25
    snapshot = (
        idx.count(),
        dict(idx.chunk_key_to_int),
        dict(idx.int_id_to_chunk),
        {key: set(value) for key, value in idx.doc_id_to_ints.items()},
        idx._activate_ids,
        idx._next_id,
    )

    real_tokenize = bm25_module.tokenize

    def flaky_tokenize(text):
        if text == "bad-token":
            raise RAGError("模拟分词失败")
        return real_tokenize(text)

    monkeypatch.setattr(bm25_module, "tokenize", flaky_tokenize)
    with pytest.raises(RAGError):
        idx.add(
            [
                make_chunk("new::0", "banana"),
                make_chunk("bad::0", "bad-token"),
            ]
        )

    assert (
        idx.count(),
        dict(idx.chunk_key_to_int),
        dict(idx.int_id_to_chunk),
        {key: set(value) for key, value in idx.doc_id_to_ints.items()},
        idx._activate_ids,
        idx._next_id,
    ) == snapshot
    assert idx.bm25 is old_bm25
    assert [item.chunk.chunk_id for item in idx.search("apple", 3)] == ["d1::0"]
    assert idx.search("banana", 3) == []

    monkeypatch.setattr(bm25_module, "tokenize", real_tokenize)

    def failing_build(tokenized):
        raise RuntimeError("模拟 BM25 构建失败")

    monkeypatch.setattr(bm25_module, "_build_bm25", failing_build)
    with pytest.raises(RuntimeError):
        idx.add([make_chunk("new2::0", "banana")])

    assert idx.count() == snapshot[0]
    assert idx.chunk_key_to_int == snapshot[1]
    assert idx.doc_id_to_ints == snapshot[3]
    assert idx._activate_ids == snapshot[4]
    assert idx._next_id == snapshot[5]
    assert idx.bm25 is old_bm25
    assert [item.chunk.chunk_id for item in idx.search("apple", 3)] == ["d1::0"]
