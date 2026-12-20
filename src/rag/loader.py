"""
文档加载器，这里面实现对不同文档的加载，对不同的文档进行不同的 Chunk 切分
"""
import hashlib
import os.path
from typing import Callable, Iterator, NamedTuple, Union
from .types import Document, LoadResult
from .errors import BinaryFileError, EncryptedPDFError
import time, re
# 导入工厂函数，用于创建/打开文档
from docx import Document as DocxDocument
# 导入真正的类，并起个别名 DocxDocument，专门用于类型注解
from docx.document import Document as DocxDocumentType
from docx.table import Table
from docx.text.paragraph import Paragraph

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z0-9]+")


class _PathCheck(NamedTuple):
    """路径检查结果。软链单独成列，便于上层做异常上报。"""

    valid: list[str]
    invalid: list[str]
    symlinked_files: list[tuple[str, str]]
    symlinked_dirs: list[tuple[str, str]]


def lexical_relpath(source: str, root: str) -> str:
    """相对语料根 ``root`` 的词法 POSIX 路径（**不解析**软链）。

    用 ``os.path.relpath`` 而不是 ``Path.resolve()``：resolve 会把
    links/guide.md 解析成它指向的 real/guide.md，两个条目就会算出同一个
    relpath（金标反查会静默错配）。这里只按字面路径求相对，软链文件保留
    自己的身份；它与目标文件的关系（alias）由摄取期按 (st_dev, st_ino) 上报。
    """
    rel = os.path.relpath(os.path.abspath(source), os.path.abspath(root))
    return rel.replace(os.sep, "/")


class DocumentLoader:
    """
    统一的文档加载模块，用户提供文件所在的路径列表，或是文件夹的路径集合。该模块会自动去寻找每个合法路径下的文件，
    如果提供的集合里面有不合法的路径，不会报错，只会把不合法的路径集合收集下来。
    """

    @staticmethod
    def _make_doc_id(path: str, root: str | None = None) -> str:
        """由相对语料根的词法 relpath 生成稳定且唯一的 doc_id。

        relpath 相对 ``root``（缺省为当前工作目录）计算，**不含绝对路径**：
        语料整体搬家或换机器（相对布局不变）时 doc_id 不变，
        (relpath, index) 金标可以直接跟到新机器的新索引上。
        只做可读 slug 会因去掉扩展名/非单词字符碰撞（如 guide.md 与 guide.txt），
        因此追加 relpath 的哈希。
        """
        base = root if root is not None else os.getcwd()
        relpath = lexical_relpath(path, base)
        slug = re.sub(r"[^\w\-]+", "_", relpath).strip("_") or "doc"
        digest = hashlib.sha256(relpath.encode("utf-8")).hexdigest()[:12]
        return f"{slug}_{digest}"

    @staticmethod
    def _count_words(text: str) -> int:
        """
        每个 CJK（中日韩）汉字算 1 个字，连续的拉丁字母/数字算 1 个词，逻辑直观。

        **当前行为** :

        - "你好 world" → 2 个汉字 + 1 个英文词 = 3

        - "abc123 测试" → 1 个英文词 + 2 个汉字 = 3

        - "hello_world" → _ 不计入，算 2（hello、world）

        - "v1.2.3" → 算 3（v1、2、3）

        """
        if not text:
            return 0
        return len(_CJK_RE.findall(text)) + len(_LATIN_RE.findall(text))

    @staticmethod
    def load(
        path: str = "",
        paths: list[str] | None = None,
        root: str | None = None,
    ) -> LoadResult:
        """
        统一的加载文件入口

        ----
        Args:
            path (str): 文件路径，默认为 ``""``
            paths (list[str]): 文件路径集合，默认是 ``None``
            root (str | None): 语料根目录；doc_id 由相对它的词法 relpath 摘要派生，
                缺省为当前工作目录。整批文件应使用同一个 root（摄取流水线传语料根）。

        Returns:
            ``LoadResult``: 装的 ``Document`` 列表、不合法路径和跳过文件
        """
        local_paths: list[str] = []
        if path:
            local_paths.append(path)
        local_paths.extend(paths or [])

        check = DocumentLoader._check_paths(local_paths)
        validate_paths = check.valid
        invalidate_paths = check.invalid

        skipped_paths: list[tuple[str, str]] = []
        documents: list[Document]= []

        # 根据具体的文件后缀名调用不同的函数
        for p in validate_paths:
            # 获取后缀（统一小写，.MD 这类大写后缀也能命中）
            suffix = os.path.splitext(p)[1].lower()
            loader: Callable | None = _LOADERS.get(suffix)
            if loader is None:
                skipped_paths.append((p, f"不支持的文件后缀类型: {suffix or '(无后缀)'}"))
                continue
            try:
                content: str = loader(p)
            except Exception as e:  # 单个文件失败只跳过它，不能拖垮整批
                skipped_paths.append((p, f"{type(e).__name__}: {e}".replace("\n", " ")[:200]))
                continue
            # if not content: # 如果加载的文件出来结果内容是空白
            #     continue
            doc_type = suffix  # 不去掉点
            word_counts = DocumentLoader._count_words(content)
            template = Document(
                doc_id=DocumentLoader._make_doc_id(p, root),
                text=content,
                metadata={
                    "type": doc_type,
                    "source": p,
                    "updated_at": os.path.getmtime(p),   # 这里其实还可以继续划分，atime, ctime
                    "word_counts": word_counts
                },
            )

            documents.append(template)

        return LoadResult(
            documents=documents,
            invalid_paths=invalidate_paths,
            skipped=skipped_paths,
            symlinked_files=check.symlinked_files,
            symlinked_dirs=check.symlinked_dirs,
        )

    @staticmethod
    def _read_link_target(path: str) -> str:
        """读取软链目标；读不到时返回空串，不能因为读不到目标就中断整批加载。"""
        try:
            return os.readlink(path)
        except OSError:
            return ""

    @staticmethod
    def _check_paths(paths: list[str]) -> _PathCheck:
        """
        检查用户输入的路径那些是正确的，对输入的列表进行分类。返回一个元组, 包括【
            - 合法且存在的路径
            - 不合法或是不存在的路径
            - 软链文件 (路径, 软链目标)
            - 软链目录 (路径, 软链目标)
        】返回的路径都已经是绝对路径了，这里自动将用户传入的相对路径自动转换和文件夹自动展开
        
        ----
        :param paths: 待处理的路径集合
        :return: :class:`_PathCheck`
        """
        if not paths:
            return _PathCheck([], [], [], [])

        validate_paths: list[str] = []
        invalidate_paths: list[str] = []
        symlinked_files: list[tuple[str, str]] = []
        symlinked_dirs: list[tuple[str, str]] = []

        for p in paths:
            if not os.path.isabs(p):
                p = os.path.abspath(p)

            # 软链目录：os.walk 默认 followlinks=False，不会递归进去，
            # 里面的文件既不会被索引也不会出现在结果里 —— 记下来交给上层上报。
            if os.path.islink(p) and os.path.isdir(p):
                symlinked_dirs.append((p, DocumentLoader._read_link_target(p)))
            elif os.path.islink(p) and os.path.isfile(p):
                symlinked_files.append((p, DocumentLoader._read_link_target(p)))

            if os.path.isfile(p):
                validate_paths.append(p)
            elif os.path.isdir(p):
                try:
                    # 递归展开目录，子目录里的文件同样算合法路径
                    for root, dirs, files in os.walk(p):
                        for name in dirs:
                            full = os.path.join(root, name)
                            if os.path.islink(full):
                                symlinked_dirs.append(
                                    (full, DocumentLoader._read_link_target(full))
                                )
                        for name in files:
                            full = os.path.join(root, name)
                            if os.path.islink(full):
                                symlinked_files.append(
                                    (full, DocumentLoader._read_link_target(full))
                                )
                            validate_paths.append(full)
                except OSError:
                    invalidate_paths.append(p)
            else:
                invalidate_paths.append(p)

        # 同一文件以相对/绝对路径重复传入时只保留一次（保序去重）
        return _PathCheck(
            valid=list(dict.fromkeys(validate_paths)),
            invalid=list(dict.fromkeys(invalidate_paths)),
            symlinked_files=list(dict.fromkeys(symlinked_files)),
            symlinked_dirs=list(dict.fromkeys(symlinked_dirs)),
        )

    @staticmethod
    def _normalize_text(raw: str) -> str:
        """统一换行，去BOM，去行尾空白，压缩连续空行"""
        raw = raw.replace("\r\n", "\n").replace("\r", "\n")         # 统一换行符
        raw = raw.replace("\u00a0", " ").replace("\ufeff", " ")     # 去连续空白
        raw = re.sub(r"[ \t]+\n", "\n", raw)            # 去行尾空白
        raw = re.sub(r"\n{3,}", "\n\n", raw)             # 压缩连续空行

        return raw.strip() # 去首尾空白

    @staticmethod
    def _read_text_file(path: str) -> str:
        """使用不同的编码标准进行探测读取，中文环境优先使用 utf-8, 再尝试 gbk"""
        with open(path, "rb") as f:
            data = f.read()

        if b"\x00" in data[:4096]:
            raise BinaryFileError(f"疑似二进制文件: {path}")
        # 先严格解码，失败再换下一个编码；errors="replace" 永远不会抛异常，
        # 拿它做探测会让 GBK 文件被当成 UTF-8 悄悄变成乱码
        for encoding in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                return data.decode(encoding)  # decode 解码，将二进制序列 b'\xxxx' 变成 str
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="replace")  # 兜底：允许有损解码

    @staticmethod
    def load_text_file(path: str) -> str:
        """加载纯文本不需要很复杂的操作, 唯一需要担心的就是文件的编码问题"""
        return DocumentLoader._normalize_text(DocumentLoader._read_text_file(path))

    @staticmethod
    def load_markdown(path: str) -> str:
        """加载 markdown 文档和纯文本的是一样的方法，只是在后续的结构分割上有区别"""
        return DocumentLoader._normalize_text(DocumentLoader._read_text_file(path))

    @staticmethod
    def load_pdf(path: str, password: str = "") -> str:
        """PDF 加载"""
        from pypdf import PdfReader, PasswordType
        reader = PdfReader(path)
        if reader.is_encrypted:
            if reader.decrypt(password) == PasswordType.NOT_DECRYPTED:
                raise EncryptedPDFError("PDF 已加密且密码无效")

        pages: list[str] = []
        for idx, page in enumerate(reader.pages):
            try:
                txt = (page.extract_text() or "").strip()
            except Exception as e:
                print(f"第 {idx} 页解析失败，{e}")
                continue
            if txt:     # 只有提取了有效内容后才添加
                pages.append(f"\n\n[[page:{idx}]]\n{txt}")   # 增加页面标记，利于后面的切分

        return DocumentLoader._normalize_text("".join(pages))

    @staticmethod
    def _heading_level(style_name: str, style_id: str) -> int | None:
        """从样式推断标题层级（1-6）；不是标题返回 None。

        - Word 内置标题的 style_id 是 Heading1..Heading9
        - 中文版样式名是 "标题 1" / "Heading 2"
        - Title、无层级的 "标题" 一律当 1 级
        """
        if style_id.startswith("Heading"):
            m = re.search(r"(\d+)", style_id)
            return min(max(int(m.group(1)), 1), 6) if m else 1
        m = re.fullmatch(r"(?:标题|Heading)\s*(\d+)", style_name)
        if m:
            return min(max(int(m.group(1)), 1), 6)
        if style_name.startswith("Title") or style_name.startswith("标题"):
            return 1
        return None

    @staticmethod
    def load_word(path: str) -> str:
        """加载 Word"""
        from docx.text.paragraph import Paragraph

        docx = DocxDocument(path)
        out: list[str] = []

        for block in DocumentLoader._iter_block_items(docx):
            if isinstance(block, Paragraph):
                # 是正文段落
                text = block.text.strip()
                if not text:
                    continue

                # --------------------------------------------------------------------------------------
                # OPTIMIZE 这里要自己查看真正的XML文档才行，这里先假设都是 3个 ###
                style_name = (block.style.name or "").strip()
                style_id = (block.style.style_id or "")
                level = DocumentLoader._heading_level(style_name, style_id)
                # print(f"style_name: {style_name},style_id: {style_id},level: {level}")

                #--------------------------------------------------------------------------------------
                if level is not None:
                    # 标题：层级来自样式，把 H1/H2 还原成 markdown 标题
                    out.append(f"\n{'#' * level} {text}\n")
                else:
                    # 内容
                    out.append(text + "\n")
            else:
                # 表格 -> 标准 Markdown 表格
                table_rows = []
                for row in block.rows:
                    cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                    table_rows.append("| " + " | ".join(cells) + " |")

                if table_rows:
                    # 第一行是表头，加分隔行
                    sep = "| " + " | ".join(["---"] * len(block.rows[0].cells)) + " |"
                    md = "\n".join([table_rows[0], sep, *table_rows[1:]])
                    out.append("\n" + md + "\n")

        return DocumentLoader._normalize_text("".join(out))

    @staticmethod
    def _iter_block_items(parent: DocxDocumentType) -> Iterator[Union[Paragraph, Table]]:
        """按文档真实顺序遍历段落和表格。

            python-docx 的 doc.paragraphs 和 doc.tables 是两个独立列表，
            直接分别遍历会让所有表格跑到最后，顺序全乱。
        """
        from docx.oxml.ns import qn

        body = parent.element.body
        for child in body.iterchildren():
            if child.tag == qn("w:p"):
                yield Paragraph(child, parent=parent)
            elif child.tag == qn("w:tbl"):
                yield Table(child, parent=parent)

    @staticmethod
    def load_html(path: str) -> str:
        from lxml import html as lxml_html

        # 传 str 而不是 bytes：bytes 会让 lxml 猜编码，缺 <meta charset> 时中文直接乱码
        text = DocumentLoader._read_text_file(path)
        text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text)  # str 输入不接受 XML 声明
        tree = lxml_html.fromstring(text)
        for bad in tree.xpath("//script|//style|//noscript"):
            parent = bad.getparent()
            if parent is not None:
                parent.remove(bad)
        # text_content() 会把块级元素直接粘在一起，先在每个块后面补一个换行
        for blk in tree.xpath("//p|//div|//li|//h1|//h2|//h3|//h4|//h5|//h6|//tr|//br"):
            blk.tail = (blk.tail or "") + "\n"
        return DocumentLoader._normalize_text(tree.text_content())

_LOADERS:dict[str, Callable] = {
        ".txt": DocumentLoader.load_text_file,
        ".md": DocumentLoader.load_markdown,
        ".pdf": DocumentLoader.load_pdf,
        ".docx": DocumentLoader.load_word,
        ".html": DocumentLoader.load_html,
    }

__all__ = [
    "DocumentLoader",
]
__version__ = "0.0.1"
__author__ = "tmt"
__license__ = "MIT"
__title__ = "loader"
