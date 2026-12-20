"""摄取流水线对语料异常（软链 / 别名 / 重复内容）的显式上报测试。

这些用例盯的是**契约**，不是实现细节：

- relpath 是金标反查 chunk 的唯一坐标，必须与源文件一一对应；
- 软链文件照常进索引，但必须被显式告知（否则用户以为语料只有一份）；
- 软链目录的内容根本没进索引（os.walk 不跟随），必须被显式告知；
- 别名（多路径 → 同一物理文件）与重复内容（不同文件 → 同一份内容）语义不同，
  必须分开报，不能混成"重复"；
- 歧义必须显式报错，不能静默返回第一条。

统一使用 HashEmbedder + 注入的自定义 token 计数器：不下载模型、不依赖网络。
"""
from pathlib import Path

import pytest

from src.rag.errors import IngestError
from src.rag.pipeline import (
    SCHEMA_VERSION,
    IndexBundle,
    IngestOptions,
    build_index,
    open_index,
)


def char_counter(text: str = "") -> int:
    """按字符数计 token：确定性强，且不触碰 HF / tiktoken。"""
    return len(text or "")


def make_options(tmp_path, **kwargs):
    params = {
        "profile": "product",
        "backend": "faiss",
        "embedder": "hash",
        "index_root": str(tmp_path / "db"),
    }
    params.update(kwargs)
    return IngestOptions(**params)


def make_corpus(tmp_path) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.md").write_text(
        "# 检索增强生成\n\nRAG 把问题编码成向量，从向量库召回片段再交给大模型生成答案。\n",
        encoding="utf-8",
    )
    (corpus / "c.md").write_text(
        "# 评测\n\n召回评测常用 Recall@5 与 MRR@10，需要先准备金标集合。\n",
        encoding="utf-8",
    )
    return corpus


def manifest_of(tmp_path, report) -> dict:
    index_dir = tmp_path / "db" / "product" / "indexes" / report.index_id
    import json

    return json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))


def relpaths_of(manifest: dict) -> set[str]:
    return {doc["relpath"] for doc in manifest["documents"].values()}


# ------------------------------------------------------------------ relpath 唯一性
def test_relpath_is_lexical_not_resolved(tmp_path):
    """软链与它的目标必须算出两个不同的 relpath。

    这是第1步的核心契约：resolve 会把 ``links/guide.md`` 算成 ``real/guide.md``，
    两条语料条目共用一个 relpath，按 (relpath, index) 反查 chunk 只会命中一条，
    金标因此被静默解析到别的文档上。
    """
    corpus = make_corpus(tmp_path)
    (corpus / "real").mkdir()
    (corpus / "real" / "guide.md").write_text(
        "# 指南\n\n这是软链指向的真实文件内容。\n", encoding="utf-8"
    )
    (corpus / "links").mkdir()
    (corpus / "links" / "guide.md").symlink_to(corpus / "real" / "guide.md")

    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    manifest = manifest_of(tmp_path, report)

    relpaths = relpaths_of(manifest)
    assert "links/guide.md" in relpaths, relpaths
    assert "real/guide.md" in relpaths, relpaths
    # 关键：没有出现同一个 relpath 承载两份文档
    assert len(manifest["documents"]) == len(relpaths)


def test_symlink_file_is_indexed_and_reported(tmp_path):
    """软链文件照常进索引（内容就是目标的内容），但必须显式上报。"""
    corpus = make_corpus(tmp_path)
    (corpus / "real").mkdir()
    (corpus / "real" / "guide.md").write_text(
        "# 指南\n\n这是软链指向的真实文件内容。\n", encoding="utf-8"
    )
    (corpus / "links").mkdir()
    link = corpus / "links" / "guide.md"
    link.symlink_to(corpus / "real" / "guide.md")

    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    manifest = manifest_of(tmp_path, report)

    # 软链文件本身进了索引
    assert "links/guide.md" in relpaths_of(manifest)
    # 但报告里明确告知
    assert [item["relpath"] for item in report.symlinked_files] == ["links/guide.md"]
    assert report.symlinked_files[0]["target"], "软链目标应被记录"
    # manifest 里也有 anomalies 段
    assert manifest["anomalies"]["symlinked_files"][0]["relpath"] == "links/guide.md"


def test_symlink_dir_contents_are_not_indexed_but_reported(tmp_path):
    """软链目录的内容根本没进索引（os.walk 不跟随），必须显式告知。

    这是最危险的一类：不报的话，用户会以为语料被完整收录了。
    """
    corpus = make_corpus(tmp_path)
    (corpus / "real").mkdir()
    (corpus / "real" / "inside.md").write_text(
        "# 目录内文件\n\n这份内容通过软链目录进入语料。\n", encoding="utf-8"
    )
    (corpus / "linked_dir").symlink_to(corpus / "real", target_is_directory=True)

    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    manifest = manifest_of(tmp_path, report)

    # 软链目录本身不在索引里（它不是文件）
    assert "linked_dir" not in relpaths_of(manifest)
    # 真实目录里的文件在索引里
    assert "real/inside.md" in relpaths_of(manifest)
    # 软链目录被显式上报，且明确知道它的内容没进索引
    assert [item["relpath"] for item in report.symlinked_dirs] == ["linked_dir"]
    assert manifest["anomalies"]["symlinked_dirs"][0]["relpath"] == "linked_dir"


# ------------------------------------------------------------------ 别名 vs 重复内容
def test_alias_group_detected_for_symlink_to_same_inode(tmp_path):
    """软链与其目标是同一物理文件 → 归为别名（不是"内容重复"）。"""
    corpus = make_corpus(tmp_path)
    (corpus / "real").mkdir()
    (corpus / "real" / "guide.md").write_text(
        "# 指南\n\n这是软链指向的真实文件内容。\n", encoding="utf-8"
    )
    (corpus / "links").mkdir()
    (corpus / "links" / "guide.md").symlink_to(corpus / "real" / "guide.md")

    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)

    assert report.alias_groups == [["links/guide.md", "real/guide.md"]]
    # 同一物理文件不算"内容重复"，那是别名概念
    assert report.duplicate_groups == []


def test_hardlink_detected_as_alias(tmp_path):
    """硬链接共享 inode → 同样是别名。"""
    corpus = make_corpus(tmp_path)
    (corpus / "copy.md").hardlink_to(corpus / "a.md")

    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)

    assert ["a.md", "copy.md"] in report.alias_groups, report.alias_groups
    assert report.duplicate_groups == []


def test_duplicate_content_grouped_separately_from_alias(tmp_path):
    """内容逐字节相同但物理文件不同 → 归为重复内容，与别名分开报。"""
    corpus = make_corpus(tmp_path)
    (corpus / "dup.md").write_text(
        (corpus / "a.md").read_text(encoding="utf-8"), encoding="utf-8"
    )

    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)

    assert report.duplicate_groups == [["a.md", "dup.md"]], report.duplicate_groups
    assert report.alias_groups == [], report.alias_groups


# ------------------------------------------------------------------ 歧义必须显式报错
def test_doc_id_for_relpath_raises_on_ambiguity():
    """同一 relpath 对应多个 doc_id 时必须报错，而不是静默返回第一条。"""
    manifest = {
        "documents": {
            "doc-a": {"doc_id": "doc-a", "relpath": "same.md"},
            "doc-b": {"doc_id": "doc-b", "relpath": "same.md"},
        }
    }
    bundle = IndexBundle(
        index_dir=Path("."),
        meta={},
        manifest=manifest,
        chunks=[],
        vector_store=None,
        bm25=None,
    )

    assert bundle.doc_ids_for_relpath("same.md") == ["doc-a", "doc-b"]
    with pytest.raises(IngestError) as excinfo:
        bundle.doc_id_for_relpath("same.md")
    assert "same.md" in str(excinfo.value)
    # 未命中仍然是 None（不是异常）
    assert bundle.doc_id_for_relpath("missing.md") is None


def test_normal_index_has_no_ambiguous_relpath(tmp_path):
    """正常入库不应出现歧义：relpath 与文档一一对应。"""
    corpus = make_corpus(tmp_path)
    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    bundle = open_index(index_root=str(tmp_path / "db"), profile="product")

    for relpath in relpaths_of(manifest_of(tmp_path, report)):
        assert len(bundle.doc_ids_for_relpath(relpath)) == 1, relpath
        assert bundle.doc_id_for_relpath(relpath) is not None


# ------------------------------------------------------------------ 报告与落盘契约
def test_manifest_has_anomalies_section_and_schema_v2(tmp_path):
    corpus = make_corpus(tmp_path)
    report = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    manifest = manifest_of(tmp_path, report)

    assert SCHEMA_VERSION == 2
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert set(manifest["anomalies"]) == {
        "symlinked_files",
        "symlinked_dirs",
        "alias_groups",
        "duplicate_groups",
    }


def test_dry_run_report_carries_anomalies(tmp_path):
    """dry-run 不写盘，但异常照样要报 —— 否则预览看不出语料有问题。"""
    corpus = make_corpus(tmp_path)
    (corpus / "dup.md").write_text(
        (corpus / "a.md").read_text(encoding="utf-8"), encoding="utf-8"
    )

    report = build_index(
        str(corpus), make_options(tmp_path, dry_run=True), token_counter=char_counter
    )

    assert report.mode == "dry-run"
    assert report.duplicate_groups == [["a.md", "dup.md"]], report.duplicate_groups
    assert not (tmp_path / "db" / "product" / "current.json").exists()


def test_index_bundle_exposes_anomalies(tmp_path):
    corpus = make_corpus(tmp_path)
    (corpus / "dup.md").write_text(
        (corpus / "a.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)

    bundle = open_index(index_root=str(tmp_path / "db"), profile="product")
    assert bundle.anomalies["duplicate_groups"] == [["a.md", "dup.md"]]


def test_anomalies_are_deterministic_across_runs(tmp_path):
    """同一语料多次入库，anomalies 必须逐字节一致（否则索引不可复现）。"""
    corpus = make_corpus(tmp_path)
    (corpus / "real").mkdir()
    (corpus / "real" / "guide.md").write_text(
        "# 指南\n\n这是软链指向的真实文件内容。\n", encoding="utf-8"
    )
    (corpus / "links").mkdir()
    (corpus / "links" / "guide.md").symlink_to(corpus / "real" / "guide.md")
    (corpus / "dup.md").write_text(
        (corpus / "a.md").read_text(encoding="utf-8"), encoding="utf-8"
    )

    first = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)
    second = build_index(str(corpus), make_options(tmp_path), token_counter=char_counter)

    def anomalies_of(report):
        return {
            "symlinked_files": report.symlinked_files,
            "symlinked_dirs": report.symlinked_dirs,
            "alias_groups": report.alias_groups,
            "duplicate_groups": report.duplicate_groups,
        }

    assert anomalies_of(first) == anomalies_of(second)
