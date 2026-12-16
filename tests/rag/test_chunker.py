"""Chunker 结构与预算回归测试；单测用 len 注入，不依赖真实 tokenizer。"""

import re
import pytest
from src.rag.chunker import Chunker
from src.rag.types import Chunk


def count(text: str) -> int:
    return len(text or "")


def make_chunker(size: int = 100, overlap: int = 10) -> Chunker:
    return Chunker(count, chunk_size=size, chunk_overlap=overlap)


def sentences(text: str) -> set[str]:
    return {
        part.strip()
        for part in re.split(r"(?<=[。！？；.!?;])\s*|\n+", text)
        if part.strip()
    }


def test_empty_and_short_document():
    chunker = make_chunker()

    assert chunker.split("doc", "") == []
    assert chunker.split("doc", "  \n\n ") == []

    chunks = chunker.split("doc", "你好。", {"source": "a.md", "title": "T"})
    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, Chunk)
    assert chunk.chunk_id == "doc::0"
    assert chunk.doc_id == "doc"
    assert chunk.text == "你好。"
    assert chunk.metadata["index"] == 0
    assert chunk.metadata["token_count"] == 3
    assert chunk.metadata["oversize"] is False
    assert chunk.metadata["source"] == "a.md"
    assert chunk.metadata["title"] == "T"


def test_heading_text_breadcrumb_and_chunk_section():
    md = "# A\n\n正文a。\n\n## B\n\n正文b。\n\n## C\n\n正文c。\n\n### D\n\n正文d。\n"
    chunker = make_chunker()

    blocks = chunker._split_by_structure(md)
    assert [b.text for b in blocks if b.kind == "heading"] == [
        "# A",
        "## B",
        "## C",
        "### D",
    ]
    assert [b.section for b in blocks if b.kind == "paragraph"] == [
        "A",
        "A > B",
        "A > C",
        "A > C > D",
    ]

    chunks = chunker.split("doc", md)
    assert [c.metadata["section"] for c in chunks] == [
        "A",
        "A > B",
        "A > C",
        "A > C > D",
    ]
    assert all(c.metadata["page"] is None for c in chunks)


def test_long_paragraph_after_heading_has_no_orphan_heading():
    md = "# 常见问题\n" + "补充说明。" * 60
    chunks = make_chunker().split("doc", md)

    assert len(chunks) > 1
    assert all(c.text.strip() != "# 常见问题" for c in chunks)
    assert chunks[0].text.startswith("# 常见问题\n")
    assert all(c.metadata["token_count"] <= 100 for c in chunks)
    assert all(not c.metadata["oversize"] for c in chunks)


def test_code_block_preserves_comments_pipes_and_blank_lines():
    md = "前文。\n\n```python\n# 注释\n| a | b |\n\nx = 1\n```\n\n后文。\n"
    chunker = make_chunker()

    blocks = chunker._split_by_structure(md)
    assert [b.kind for b in blocks] == ["paragraph", "code", "paragraph"]
    code = next(b.text for b in blocks if b.kind == "code")
    assert code == "```python\n# 注释\n| a | b |\n\nx = 1\n```"
    assert blocks[-1].text == "后文。"
    assert chunker._split_by_structure("```\na\n")[0].kind == "code"


def test_table_keeps_separator_and_does_not_swallow_following_text():
    md = (
        "| 变量 | 必填 |\n"
        "| --- | --- |\n"
        "| MODEL_ID | 是 |\n"
        "| API_KEY | 是 |\n\n"
        + "表格后正文。" * 12
        + "\n"
    )
    chunker = make_chunker()

    blocks = chunker._split_by_structure(md)
    assert [b.kind for b in blocks] == ["table", "paragraph"]
    table = blocks[0].text
    assert "| --- | --- |" in table
    assert "| MODEL_ID | 是 |" in table
    assert "| API_KEY | 是 |" in table

    chunks = chunker.split("doc", md)
    assert len(chunks) >= 2
    assert any("表格后正文。" in c.text for c in chunks)
    assert "API_KEY" not in chunks[-1].text


def test_single_pipe_line_and_inline_pipe_stay_paragraphs():
    chunker = make_chunker()

    blocks = chunker._split_by_structure("| a | b |")
    assert len(blocks) == 1
    assert blocks[0].kind == "paragraph"
    assert chunker._split_by_structure("正文 | 带竖线。")[0].kind == "paragraph"


def test_oversized_atomic_blocks_are_whole_and_flagged():
    chunker = make_chunker()
    big_table = "| a | b |\n| --- | --- |\n" + "| 数据 | 值 |\n" * 20
    chunks = chunker.split("doc", big_table)
    assert len(chunks) == 1
    assert chunks[0].metadata["oversize"] is True
    assert chunks[0].metadata["token_count"] > 100
    assert chunks[0].text == big_table.strip()

    big_code = "```python\n" + "\n".join(f"x{i} = {i}" for i in range(30)) + "\n```"
    chunks = chunker.split("doc", "# 标题\n\n" + big_code)
    assert len(chunks) == 1
    assert chunks[0].metadata["oversize"] is True
    assert chunks[0].text.startswith("# 标题\n")
    assert chunks[0].text.endswith("```")

    small_code = "```\nx=1\n```"
    chunks = chunker.split("doc", "# A\n\n" + small_code)
    assert len(chunks) == 1
    assert chunks[0].metadata["oversize"] is False


def test_oversized_table_after_heading_and_following_text():
    md = (
        "# 数据\n\n"
        "| a | b |\n"
        "| --- | --- |\n"
        + "| x | y |\n" * 20
        + "\n接下来看说明。\n"
    )
    chunks = make_chunker().split("doc", md)

    assert chunks[0].metadata["oversize"] is True
    assert chunks[0].text.startswith("# 数据\n| a | b |")
    assert any("接下来看说明。" in c.text for c in chunks)
    assert all("接下来看说明。" not in c.text for c in chunks[:1])


def test_page_markers_update_page_and_are_stripped():
    md = (
        "[[page:3]]\n第三页正文。\n\n"
        "| a | b |\n| --- | --- |\n| 1 | 2 |\n\n"
        "[[page:4]]\n第四页正文。\n"
    )
    chunker = make_chunker()

    blocks = chunker._split_by_structure(md)
    assert all("[[page:" not in b.text for b in blocks)
    assert [b.page for b in blocks] == [3, 3, 4]

    chunks = chunker.split("doc", md)
    assert all("[[page:" not in c.text for c in chunks)
    assert [c.metadata["page"] for c in chunks] == [3, 4]

    chunks = chunker.split("doc", "## 章节\n[[page:5]]\n内容。\n")
    assert len(chunks) == 1
    assert chunks[0].metadata["page"] == 5


def test_long_paragraph_budget_and_sentence_overlap():
    para = "这是第一句话。" + "。".join(f"第{i}句内容稍微长一点点" for i in range(2, 40)) + "。"
    chunks = make_chunker(size=100, overlap=30).split("doc", para)

    assert len(chunks) > 1
    assert all(0 < c.metadata["token_count"] <= 100 for c in chunks)
    assert all(
        sentences(chunks[i].text) & sentences(chunks[i + 1].text)
        for i in range(len(chunks) - 1)
    )
    assert {c.chunk_id for c in chunks} == {f"doc::{i}" for i in range(len(chunks))}
    assert [c.metadata["index"] for c in chunks] == list(range(len(chunks)))
    assert all(not c.metadata["oversize"] for c in chunks)

    original = sentences(para)
    covered = set().union(*(sentences(c.text) for c in chunks))
    assert original <= covered


def test_section_boundary_does_not_carry_previous_overlap():
    md = "# A\n" + "甲。" * 80 + "\n# B\n乙文。\n"
    chunks = make_chunker().split("doc", md)

    b_chunks = [c for c in chunks if c.metadata["section"] == "B"]
    assert b_chunks
    assert all("甲" not in c.text for c in b_chunks)
    assert b_chunks[0].text.startswith("# B")


def test_unpunctuated_long_text_is_hard_split_with_overlap():
    chunker = make_chunker(size=100, overlap=10)
    chunks = chunker.split("doc", "a" * 250)

    assert len(chunks) >= 3
    assert all(c.metadata["token_count"] <= 100 for c in chunks)
    assert all(c.text.strip() for c in chunks)
    assert chunks[1].text.startswith(chunks[0].text[-10:])
    assert all(not c.metadata["oversize"] for c in chunks)


@pytest.mark.parametrize(
    "size,overlap",
    [(0, 0), (100, -1), (100, 100), (100, 150)],
)
def test_invalid_chunk_parameters_raise_value_error(size: int, overlap: int):
    with pytest.raises(ValueError):
        Chunker(count, chunk_size=size, chunk_overlap=overlap)


def test_consecutive_headings_stay_with_body():
    md = "前言。\n\n# A\n\n## B\n\n正文内容。\n"
    chunks = make_chunker().split("doc", md)

    assert any("# A" in c.text and "## B" in c.text and "正文内容。" in c.text for c in chunks)
    assert all(c.text.strip() != "## B" for c in chunks)


def test_real_tokenizer_budget_smoke():
    try:
        from src.rag.tokenizer import default_tokenizer
    except Exception as exc:  # transformers 与 tiktoken 都不可用时跳过
        pytest.skip(f"no tokenizer backend available: {exc}")

    md = (
        "# 部署指南\n\n"
        "[[page:1]]\n这是一段较长的部署说明，包含多个句子。它用于验证真实分词器下的预算控制。"
        "继续补充说明，确保文档可以产生多个分块。\n\n"
        "## 配置\n\n"
        "| 变量 | 必填 |\n| --- | --- |\n| MODEL_ID | 是 |\n| API_KEY | 是 |\n\n"
        "```python\n# 注释\n| not | table |\n\nprint('ok')\n```\n\n"
        "[[page:3]]\n第三页正文，继续描述运行步骤和注意事项，确保内容足够产生独立分块。\n\n"
        "[[page:4]]\n第四页正文，补充最后一段说明。\n"
    )
    chunker = Chunker(default_tokenizer, chunk_size=120, chunk_overlap=20)
    chunks = chunker.split("doc", md)

    assert len(chunks) >= 2
    assert all(c.metadata["token_count"] <= 120 for c in chunks)
    assert all(c.metadata["token_count"] == default_tokenizer(c.text) for c in chunks)
    assert all("[[page:" not in c.text for c in chunks)
    combined = "\n".join(c.text for c in chunks)
    assert "| --- | --- |" in combined
    assert "# 注释" in combined and "| not | table |" in combined
    for c in chunks:
        assert c.text.count("```") % 2 == 0
