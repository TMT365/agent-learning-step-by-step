"""
文件加载器的测试 pytest -s tests/rag/test_rag_document_load.py::
"""

from src.rag.loader import DocumentLoader
from src.rag.types import LoadResult, Document
import pytest
from docx import Document as DocxDocument

doc_loader = DocumentLoader()

def test_single_file_path_check():
    """测试单个文件路径的输入是否会被正确的分类"""
    # pytest -s tests/rag/test_rag_document_load.py::test_single_file_path_check

    # 相对路径
    load_result: LoadResult = doc_loader.load("./tests/rag/files/test-1.md")
    docu: list[Document] = load_result.documents
    invalid_paths: list[str] = load_result.invalid_paths
    skipped: list[tuple[str, str]] = load_result.skipped

    assert load_result
    assert docu[0].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-1_md_f580c972baa8"
    assert docu[0].text == ""
    assert docu[0].metadata["type"] == ".md"
    assert docu[0].metadata["source"] == "/home/tmt/code/Python/Agent/tests/rag/files/test-1.md"
    assert docu[0].metadata["word_counts"] == 0
    assert invalid_paths == []
    assert skipped == []

def test_multiple_file_paths():
    """测试输入路径集合是否会正确处理"""
    # pytest -s tests/rag/test_rag_document_load.py::test_multiple_file_paths

    paths = ["/home/tmt/code/Python/Agent/tests/rag/files/test-1.md",
            "../Agent/tests/rag/files/test-2.md",
            "tests/rag/files/test-4.txt",
            "tests/rag/files/test-5.txt"
        ]
    load_result: LoadResult = doc_loader.load(paths=paths)
    docus: list[Document] = load_result.documents
    invalid_paths: list[str] = load_result.invalid_paths
    skipped: list[tuple[str, str]] = load_result.skipped

    assert len(docus) == 3
    assert docus[0].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-1_md_f580c972baa8"
    assert docus[1].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-2_md_a874402dd9fc"
    assert docus[2].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-4_txt_0cbaaf13ed20"

    assert len(invalid_paths) == 1
    assert invalid_paths[0] == "/home/tmt/code/Python/Agent/tests/rag/files/test-5.txt"

    assert len(skipped) == 0


def test_file_loading_with_content():
    """带有内容的测试"""
    # pytest -s tests/rag/test_rag_document_load.py::test_file_loading_with_content

    paths = ["/home/tmt/code/Python/Agent/tests/rag/files/test-1.md",
            "../Agent/tests/rag/files/test-2.md",
            "tests/rag/files/test-4.txt",
            "tests/rag/files/test-5.txt"
        ]
    load_result: LoadResult = doc_loader.load(paths=paths)
    docus: list[Document] = load_result.documents
    invalid_paths: list[str] = load_result.invalid_paths
    skipped: list[tuple[str, str]] = load_result.skipped

    assert len(docus) == 3
    assert docus[0].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-1_md_f580c972baa8"
    assert docus[1].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-2_md_a874402dd9fc"
    assert docus[2].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-4_txt_0cbaaf13ed20"

    assert len(invalid_paths) == 1
    assert invalid_paths[0] == "/home/tmt/code/Python/Agent/tests/rag/files/test-5.txt"

    assert len(skipped) == 0


def test_file_loaded_result_is_corrent():
    """测试加载后文件的内容是否正确，是否进行了空行压缩等等操作"""
    # pytest -s tests/rag/test_rag_document_load.py::test_file_loaded_result_is_corrent

    paths = ["/home/tmt/code/Python/Agent/tests/rag/files/test-7.md",
            "tests/rag/files/test-6.txt",
            "tests/rag/files/test-5.docx"
        ]
    load_result: LoadResult = doc_loader.load(paths=paths)
    docus: list[Document] = load_result.documents
    invalid_paths: list[str] = load_result.invalid_paths
    skipped: list[tuple[str, str]] = load_result.skipped

    assert len(docus) == 3
    assert docus[0].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-7_md_de0bc3b6de2b"
    assert docus[1].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-6_txt_58ab73b2227c"
    assert docus[2].doc_id == "home_tmt_code_Python_Agent_tests_rag_files_test-5_docx_98f39282acba"

    assert len(invalid_paths) == 0
    assert len(skipped) == 0

    assert docus[0].text == "# 测试1\n\n这是MD文档的加载测试\n\n|---|---|---|\n|1|2|3|\n|4|5|6|"
    assert docus[0].metadata["word_counts"] == 19
    assert docus[1].text == "测试TXT文件\n\n如果能正常加载"
    assert docus[1].metadata["word_counts"] == 12
    assert docus[2].text == "# 测试1\n你好，hello world\n\n| 1 | 2 | 3 |\n| --- | --- | --- |\n| 4 | 5 | 6 |"
    assert docus[2].metadata["word_counts"] == 13


def test_unsupported_suffix_is_skipped_not_fatal(tmp_path):
    """不支持的 .csv 后缀如果刚好是 UTF-8，应该记录到 skipped 而不是崩溃"""
    csv_path = tmp_path / "a.csv"
    csv_path.write_text("x,y\n1,2\n", encoding="utf-8")

    load_result: LoadResult = doc_loader.load(str(csv_path))

    assert load_result.documents == []
    assert load_result.skipped == [(str(csv_path), "不支持的文件后缀类型: .csv")]


def test_unsupported_suffix_does_not_drag_down_batch(tmp_path):
    """一个不支持的后缀不能拖垮同批次的合法文件"""
    bad = tmp_path / "a.csv"
    bad.write_text("x,y\n1,2\n", encoding="utf-8")

    load_result: LoadResult = doc_loader.load(
        paths=["tests/rag/files/test-7.md", str(bad)]
    )

    assert len(load_result.documents) == 1
    assert load_result.skipped == [(str(bad), "不支持的文件后缀类型: .csv")]


def test_binary_file_with_text_suffix_is_skipped(tmp_path):
    """二进制伪装成 .txt 应该抛出自定义 BinaryFileError 并被记入 skipped"""
    bin_path = tmp_path / "bin.txt"
    bin_path.write_bytes(b"PK\x03\x04\x00\x00hello\x00\x00binary")

    load_result: LoadResult = doc_loader.load(str(bin_path))

    assert load_result.documents == []
    assert len(load_result.skipped) == 1
    assert load_result.skipped[0][0] == str(bin_path)
    assert load_result.skipped[0][1].startswith("BinaryFileError: ")


def test_bad_docx_does_not_drag_down_batch(tmp_path):
    """损坏的 docx 只跳过它自己，同批其余文件照常加载"""
    bad = tmp_path / "bad.docx"
    bad.write_bytes(b"not a zip at all")

    load_result: LoadResult = doc_loader.load(
        paths=["tests/rag/files/test-7.md", str(bad)]
    )

    assert len(load_result.documents) == 1
    assert load_result.documents[0].metadata["source"].endswith("test-7.md")
    assert len(load_result.skipped) == 1
    assert load_result.skipped[0][0] == str(bad)
    assert load_result.skipped[0][1].startswith("PackageNotFoundError: ")


def test_word_heading_levels_are_preserved(tmp_path):
    """Word 的 H1/H2/H3 应该还原成对应数量的 #，而不是一律 ###"""
    path = tmp_path / "h.docx"
    d = DocxDocument()
    d.add_heading("第一章 概述", level=1)
    d.add_heading("1.1 背景", level=2)
    d.add_heading("细节", level=3)
    d.add_paragraph("正文")
    d.save(path)

    doc = doc_loader.load(str(path)).documents[0]

    assert doc.text == "# 第一章 概述\n\n## 1.1 背景\n\n### 细节\n正文"


def test_html_encoding_and_block_separation(tmp_path):
    """没有 <meta charset> 的 UTF-8 HTML 不能乱码；块级元素之间要有分隔"""
    path = tmp_path / "p.html"
    path.write_text(
        "<html><body><h1>标题</h1><p>第一段</p><p>第二段</p>"
        "<ul><li>项A</li><li>项B</li></ul>"
        "<script>alert(1)</script></body></html>",
        encoding="utf-8",
    )

    doc = doc_loader.load(str(path)).documents[0]

    assert doc.text == "标题\n第一段\n第二段\n项A\n项B"


def test_html_with_xml_declaration_is_parsed(tmp_path):
    """带 XML 声明的 XHTML 不能因 str 输入限制而失败"""
    path = tmp_path / "x.html"
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html><body><p>甲</p><p>乙</p></body></html>',
        encoding="utf-8",
    )

    load_result: LoadResult = doc_loader.load(str(path))

    assert load_result.skipped == []
    assert load_result.documents[0].text == "甲\n乙"


def test_gbk_text_file_is_decoded(tmp_path):
    """GBK 编码文件不能因为 errors='replace' 静默变成乱码"""
    path = tmp_path / "gbk.txt"
    path.write_bytes("中文编码测试".encode("gb18030"))

    doc = doc_loader.load(str(path)).documents[0]

    assert doc.text == "中文编码测试"
    assert "\ufffd" not in doc.text


def test_duplicate_paths_are_deduped():
    """同一文件以相对/绝对路径重复传入时只产出一个 Document"""
    abs_path = "/home/tmt/code/Python/Agent/tests/rag/files/test-7.md"
    load_result: LoadResult = doc_loader.load(
        paths=["tests/rag/files/test-7.md", abs_path, abs_path]
    )

    assert len(load_result.documents) == 1


def test_directory_is_scanned_recursively(tmp_path):
    """目录要递归展开，子目录里的文件不能静默丢弃"""
    sub = tmp_path / "sub"
    (sub / "inner").mkdir(parents=True)
    (sub / "a.md").write_text("# a", encoding="utf-8")
    (sub / "inner" / "b.md").write_text("# b", encoding="utf-8")

    load_result: LoadResult = doc_loader.load(str(sub))

    sources = sorted(d.metadata["source"] for d in load_result.documents)
    assert sources == [str(sub / "a.md"), str(sub / "inner" / "b.md")]
    assert load_result.invalid_paths == []


def test_same_stem_files_get_distinct_doc_ids_and_chunk_ids(tmp_path):
    """同目录同名不同后缀（guide.md / guide.txt）不能共用 doc_id 与 chunk_id。"""
    from src.rag.chunker import Chunker

    md = tmp_path / "guide.md"
    txt = tmp_path / "guide.txt"
    md.write_text("指南正文", encoding="utf-8")
    txt.write_text("指南纯文本", encoding="utf-8")

    docs = doc_loader.load(paths=[str(md), str(txt)]).documents

    assert len(docs) == 2
    assert len({doc.doc_id for doc in docs}) == 2
    chunker = Chunker(token_counter=len, chunk_size=100, chunk_overlap=0)
    chunk_ids = [
        chunk.chunk_id
        for doc in docs
        for chunk in chunker.split(doc.doc_id, doc.text)
    ]
    assert len(chunk_ids) == 2
    assert len(set(chunk_ids)) == 2
