"""doc_id / chunk_id 可移植性：由相对语料根的词法 relpath 派生，不含绝对路径。

旧契约里 ``doc_id = slug(绝对路径) + sha256(绝对路径)``，``chunk_id`` 再嵌 doc_id：
换机器或换目录（哪怕语料相对布局一模一样）后，金标里的 (relpath, index) 还在，
chunk_id 却永远对不上。下面的回归钉死：同一个 relpath 在两个不同根下，
doc_id 与 chunk_id 必须一致。
"""
import hashlib
import re
from pathlib import Path

from src.rag.loader import DocumentLoader
from src.rag.pipeline import IngestOptions, build_index, open_index


def char_counter(text: str = "") -> int:
    return len(text or "")


def expected_doc_id(relpath: str) -> str:
    slug = re.sub(r"[^\w\-]+", "_", relpath).strip("_")
    digest = hashlib.sha256(relpath.encode("utf-8")).hexdigest()[:12]
    return f"{slug}_{digest}"


def write_corpus(root: Path) -> None:
    (root / "nested").mkdir(parents=True)
    (root / "nested" / "guide.md").write_text(
        "# 指南\n\n第一段：检索增强生成。\n\n第二段：分块与重叠。\n", encoding="utf-8"
    )
    (root / "note.txt").write_text("笔记内容\n", encoding="utf-8")


def make_options(tmp_path: Path, name: str) -> IngestOptions:
    return IngestOptions(
        profile="product",
        backend="faiss",
        embedder="hash",
        index_root=str(tmp_path / name),
    )


def test_doc_id_is_relpath_digest_and_portable(tmp_path):
    docs_a = tmp_path / "a" / "docs"
    docs_b = tmp_path / "b" / "elsewhere" / "docs"
    write_corpus(docs_a)
    write_corpus(docs_b)

    a = DocumentLoader.load(path=str(docs_a), root=str(docs_a)).documents
    b = DocumentLoader.load(path=str(docs_b), root=str(docs_b)).documents

    ids_a = sorted(doc.doc_id for doc in a)
    ids_b = sorted(doc.doc_id for doc in b)
    assert ids_a == ids_b
    assert ids_a == sorted(
        [expected_doc_id("nested/guide.md"), expected_doc_id("note.txt")]
    )
    for doc_id in ids_a:
        assert str(tmp_path) not in doc_id


def test_default_root_is_cwd(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# A\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    doc = DocumentLoader.load(path="docs/a.md").documents[0]

    assert doc.doc_id == expected_doc_id("docs/a.md")


def test_symlink_doc_id_uses_its_own_relpath(tmp_path):
    corpus = tmp_path / "docs"
    (corpus / "real").mkdir(parents=True)
    (corpus / "real" / "guide.md").write_text("# 指南\n", encoding="utf-8")
    (corpus / "links").mkdir()
    (corpus / "links" / "guide.md").symlink_to(corpus / "real" / "guide.md")

    docs = DocumentLoader.load(path=str(corpus), root=str(corpus)).documents
    ids = {doc.doc_id for doc in docs}

    assert ids == {
        expected_doc_id("real/guide.md"),
        expected_doc_id("links/guide.md"),
    }


def test_chunk_ids_are_stable_across_corpus_locations(tmp_path):
    corpus_a = tmp_path / "a" / "docs"
    corpus_b = tmp_path / "b" / "elsewhere" / "docs"
    write_corpus(corpus_a)
    write_corpus(corpus_b)

    build_index(str(corpus_a), make_options(tmp_path, "db-a"), token_counter=char_counter)
    build_index(str(corpus_b), make_options(tmp_path, "db-b"), token_counter=char_counter)
    bundle_a = open_index(index_root=str(tmp_path / "db-a"), profile="product")
    bundle_b = open_index(index_root=str(tmp_path / "db-b"), profile="product")

    assert bundle_a.count() == bundle_b.count() > 0
    for relpath in ("nested/guide.md", "note.txt"):
        assert bundle_a.doc_id_for_relpath(relpath) == expected_doc_id(relpath)
        assert bundle_a.doc_id_for_relpath(relpath) == bundle_b.doc_id_for_relpath(
            relpath
        )
        chunks_a = bundle_a.chunks_by_relpath(relpath)
        chunks_b = bundle_b.chunks_by_relpath(relpath)
        assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
        assert [c.text for c in chunks_a] == [c.text for c in chunks_b]
        for chunk in chunks_a:
            assert str(tmp_path) not in chunk.chunk_id
