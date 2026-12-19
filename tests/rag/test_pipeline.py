"""摄取流水线（src/rag/pipeline.py）的落盘契约、幂等与重建策略测试。

统一使用 HashEmbedder + 注入的自定义 token 计数器：不下载模型、不依赖网络，
并且让 config_hash 的 tokenizer_kind 固定为 "custom"，结果可复现。
"""
import json

import pytest

from src.rag.errors import IngestError, RAGError
from src.rag.pipeline import (
    DEFAULT_CANDIDATE_K,
    IndexConfig,
    IngestOptions,
    IngestReport,
    build_index,
    open_index,
)


def char_counter(text: str = "") -> int:
    """按字符数计 token：确定性强，且不触碰 HF / tiktoken。"""
    return len(text or "")


def make_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    (corpus / "sub").mkdir(parents=True)
    (corpus / "a.md").write_text(
        "# 检索增强生成\n\nRAG 把问题编码成向量，从向量库召回片段再交给大模型生成答案。\n",
        encoding="utf-8",
    )
    (corpus / "sub" / "b.txt").write_text(
        "Faiss 使用 IndexFlatIP 做精确内积检索，适合小规模语料。\n", encoding="utf-8",
    )
    (corpus / "c.md").write_text(
        "# 评测\n\n召回评测常用 Recall@5 与 MRR@10，需要先准备金标集合。\n", encoding="utf-8",
    )
    return corpus


def make_options(tmp_path, **kwargs):
    params = {
        "profile": "product",
        "backend": "faiss",
        "embedder": "hash",
        "index_root": str(tmp_path / "db"),
    }
    params.update(kwargs)
    return IngestOptions(**params)


def read_chunks(index_dir):
    path = index_dir / "chunks.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------- 落盘契约
def test_build_index_creates_versioned_layout(tmp_path):
    corpus = make_corpus(tmp_path)
    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)

    assert isinstance(report, IngestReport)
    assert report.mode == "full"
    assert report.documents_total == 3
    assert report.chunks_total == 3
    assert report.added == ["a.md", "c.md", "sub/b.txt"]

    profile_root = tmp_path / "db" / "product"
    index_dir = profile_root / "indexes" / report.index_id
    assert report.index_id.startswith("idx-")
    assert (profile_root / "current.json").is_file()
    for name in ("index_meta.json", "manifest.json", "chunks.jsonl", "ingest_report.json"):
        assert (index_dir / name).is_file(), name

    pointer = json.loads((profile_root / "current.json").read_text(encoding="utf-8"))
    assert pointer["index_id"] == report.index_id
    assert pointer["config_hash"] == report.config_hash


def test_chunks_jsonl_is_source_of_truth_with_relpath(tmp_path):
    corpus = make_corpus(tmp_path)
    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    index_dir = tmp_path / "db" / "product" / "indexes" / report.index_id

    chunks = read_chunks(index_dir)
    assert len(chunks) == report.chunks_total
    assert {c["metadata"]["relpath"] for c in chunks} == {"a.md", "c.md", "sub/b.txt"}
    assert all(c["doc_id"] and c["chunk_id"] and c["text"] for c in chunks)

    meta = json.loads((index_dir / "index_meta.json").read_text(encoding="utf-8"))
    assert meta["config_hash"] == report.config_hash
    assert meta["counts"] == {"documents": 3, "chunks": 3}

    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["documents"]) == 3
    assert set(manifest["documents"]) == {
        doc["doc_id"] for doc in manifest["documents"].values()
    }
    assert manifest["total_chunks"] == 3
    assert sum(doc["chunk_count"] for doc in manifest["documents"].values()) == 3


def test_chunk_metadata_keeps_loader_contract_and_adds_relpath(tmp_path):
    corpus = make_corpus(tmp_path)
    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    bundle = open_index(index_root=str(tmp_path / "db"), profile="product")

    chunk = bundle.chunks[0]
    assert chunk.metadata.get("source")  # loader 的绝对路径仍在
    assert chunk.metadata.get("relpath")  # 追加相对路径
    assert bundle.doc_id_for_relpath(chunk.metadata["relpath"]) == chunk.doc_id


# --------------------------------------------------------------------- 幂等与增量
def test_second_run_is_idempotent_and_byte_identical(tmp_path):
    corpus = make_corpus(tmp_path)
    options = make_options(tmp_path)
    first = build_index(str(corpus), options, token_counter=char_counter)
    index_dir = tmp_path / "db" / "product" / "indexes" / first.index_id
    before = (index_dir / "chunks.jsonl").read_bytes()

    second = build_index(str(corpus), options, token_counter=char_counter)

    assert second.mode == "incremental"
    assert second.added == [] and second.updated == [] and second.removed == []
    assert sorted(second.unchanged) == ["a.md", "c.md", "sub/b.txt"]
    assert second.index_id == first.index_id
    assert (index_dir / "chunks.jsonl").read_bytes() == before


def test_modified_document_is_rechunked_and_replaced(tmp_path):
    corpus = make_corpus(tmp_path)
    options = make_options(tmp_path)
    build_index(str(corpus), options, token_counter=char_counter)

    (corpus / "a.md").write_text("# 检索增强生成\n\n改成另一段完全不同的正文内容。\n", encoding="utf-8")
    report = build_index(str(corpus), options, token_counter=char_counter)

    assert report.mode == "incremental"
    assert report.updated == ["a.md"]
    assert report.chunks_updated >= 1

    bundle = open_index(index_root=str(tmp_path / "db"), profile="product")
    assert bundle.vector_store.count() == bundle.count()
    texts = [c.text for c in bundle.chunks if c.metadata.get("relpath") == "a.md"]
    assert any("另一段完全不同" in t for t in texts)


def test_added_and_removed_documents_are_applied(tmp_path):
    corpus = make_corpus(tmp_path)
    options = make_options(tmp_path)
    build_index(str(corpus), options, token_counter=char_counter)

    (corpus / "d.md").write_text("# 新文档\n\n新增一篇介绍混合检索的文档。\n", encoding="utf-8")
    added = build_index(str(corpus), options, token_counter=char_counter)
    assert added.added == ["d.md"]

    (corpus / "c.md").unlink()
    removed = build_index(str(corpus), options, token_counter=char_counter)
    assert removed.removed == ["c.md"]
    assert removed.chunks_total == added.chunks_total - 1

    bundle = open_index(index_root=str(tmp_path / "db"), profile="product")
    assert bundle.doc_id_for_relpath("c.md") is None
    assert all(c.metadata.get("relpath") != "c.md" for c in bundle.chunks)
    assert bundle.vector_store.count() == bundle.count()


# --------------------------------------------------------------------- 版本化与重建
def test_config_change_creates_new_index_and_keeps_old(tmp_path):
    corpus = make_corpus(tmp_path)
    base = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)

    changed = build_index(
        str(corpus), make_options(tmp_path, chunk_size=200), token_counter=char_counter
    )

    assert changed.index_id != base.index_id
    assert changed.config_hash != base.config_hash
    assert changed.mode == "full"

    old_dir = tmp_path / "db" / "product" / "indexes" / base.index_id
    assert old_dir.is_dir()
    old_bundle = open_index(index_dir=old_dir)
    assert old_bundle.count() == base.chunks_total


def test_rebuild_option_forces_new_version(tmp_path):
    corpus = make_corpus(tmp_path)
    base = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    rebuilt = build_index(
        str(corpus), make_options(tmp_path, rebuild=True), token_counter=char_counter
    )
    assert rebuilt.mode == "full"
    assert rebuilt.index_id != base.index_id
    assert rebuilt.rebuilt_reason == "rebuild_requested"


def test_prune_removes_old_versions(tmp_path):
    corpus = make_corpus(tmp_path)
    build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    build_index(str(corpus), make_options(tmp_path, chunk_size=200), token_counter=char_counter)

    report = build_index(
        str(corpus),
        make_options(tmp_path, chunk_size=200, prune=True, keep_versions=1),
        token_counter=char_counter,
    )
    indexes = tmp_path / "db" / "product" / "indexes"
    remaining = [p for p in indexes.iterdir() if p.is_dir()]
    assert len(remaining) == 1
    assert remaining[0].name == report.index_id
    assert report.pruned_dirs


def test_dry_run_does_not_write(tmp_path):
    corpus = make_corpus(tmp_path)
    options = make_options(tmp_path)
    report = build_index(str(corpus), options, token_counter=char_counter, )
    index_dir = tmp_path / "db" / "product" / "indexes" / report.index_id
    before = (index_dir / "chunks.jsonl").read_bytes()
    pointer_before = (tmp_path / "db" / "product" / "current.json").read_bytes()

    dry = build_index(
        str(corpus), make_options(tmp_path, dry_run=True), token_counter=char_counter
    )
    assert dry.mode == "dry-run"
    assert dry.added == []
    assert dry.updated == []
    assert sorted(dry.unchanged) == ["a.md", "c.md", "sub/b.txt"]
    assert (index_dir / "chunks.jsonl").read_bytes() == before
    assert (tmp_path / "db" / "product" / "current.json").read_bytes() == pointer_before


# --------------------------------------------------------------------- 打开与检索
def test_open_index_rebuilds_bm25_and_supports_modes(tmp_path):
    corpus = make_corpus(tmp_path)
    build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)

    bundle = open_index(index_root=str(tmp_path / "db"), profile="product")

    assert bundle.count() == 3
    assert bundle.bm25.count() == 3

    sparse = bundle.search("评测 Recall MRR", top_k=3, mode="sparse")
    assert sparse and any(h.chunk.metadata.get("relpath") == "c.md" for h in sparse)

    dense = bundle.search("向量检索", top_k=3, mode="dense")
    assert dense and all(h.dense_rank is not None for h in dense)

    hybrid = bundle.search("向量检索", top_k=3, mode="hybrid")
    assert hybrid
    scores = [h.score for h in hybrid]
    assert scores == sorted(scores, reverse=True)


def test_search_rejects_invalid_arguments(tmp_path):
    corpus = make_corpus(tmp_path)
    build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    bundle = open_index(index_root=str(tmp_path / "db"), profile="product")

    with pytest.raises(ValueError):
        bundle.search("查询", top_k=0)
    with pytest.raises(ValueError):
        bundle.search("查询", top_k=5, mode="unknown")


def test_open_index_detects_vector_count_mismatch(tmp_path):
    corpus = make_corpus(tmp_path)
    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    index_dir = tmp_path / "db" / "product" / "indexes" / report.index_id

    lines = (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    (index_dir / "chunks.jsonl").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(IngestError):
        open_index(index_root=str(tmp_path / "db"), profile="product")


def test_open_index_without_pointer_raises(tmp_path):
    with pytest.raises(IngestError):
        open_index(index_root=str(tmp_path / "db"), profile="product")


# --------------------------------------------------------------------- 参数与配置
def test_invalid_options_are_rejected(tmp_path):
    corpus = make_corpus(tmp_path)

    with pytest.raises(IngestError):
        build_index(str(corpus), make_options(tmp_path, backend="unknown"), token_counter=char_counter)
    with pytest.raises(IngestError):
        build_index(str(corpus), make_options(tmp_path, embedder="unknown"), token_counter=char_counter)
    with pytest.raises(IngestError):
        build_index(str(corpus), make_options(tmp_path, chunk_size=0), token_counter=char_counter)
    with pytest.raises(IngestError):
        build_index(
            str(corpus),
            make_options(tmp_path, chunk_size=100, chunk_overlap=100),
            token_counter=char_counter,
        )
    with pytest.raises(IngestError):
        build_index(str(corpus), make_options(tmp_path, profile="bad/name"), token_counter=char_counter)


def test_missing_or_non_directory_corpus_raises(tmp_path):
    with pytest.raises(IngestError):
        build_index(str(tmp_path / "nope"), make_options(tmp_path), token_counter=char_counter)

    a_file = tmp_path / "a.md"
    a_file.write_text("x", encoding="utf-8")
    with pytest.raises(IngestError):
        build_index(str(a_file), make_options(tmp_path), token_counter=char_counter)


def test_index_root_inside_corpus_is_rejected(tmp_path):
    corpus = make_corpus(tmp_path)
    with pytest.raises(IngestError):
        build_index(
            str(corpus),
            make_options(tmp_path, index_root=str(corpus / "inner")),
            token_counter=char_counter,
        )


def test_config_hash_tracks_tokenizer_kind():
    base = IndexConfig(
        corpus_root="/tmp/corpus",
        profile="product",
        backend="faiss",
        embedder_kind="hash",
        embedder_model="hash",
        embedder_dim=256,
        query_prefix="",
        chunk_size=400,
        chunk_overlap=60,
        tokenizer_model="custom",
        tokenizer_kind="custom",
    )
    other = IndexConfig.from_dict({**base.to_dict(), "tokenizer": {"model": "custom", "kind": "tiktoken"}})
    assert base.config_hash != other.config_hash
    assert IndexConfig.from_dict(base.to_dict()).config_hash == base.config_hash


def test_ingest_error_is_rag_error():
    assert issubclass(IngestError, RAGError)
