"""
继 Document 文档加载之后，是 Chunk 分块模块。三个阶段：
    1. _split_by_structure：按 Markdown 结构切成 heading / paragraph / table / code（并处理 [[page:n]]）
    2. _split_by_paragraph：把 paragraph 细分成 sentence，其余块原样透传
    3. _split_by_token：按 token 预算装块、生成 overlap、处理超长块，输出 Chunk
"""
from __future__ import annotations

import re
from typing import Any, Callable
from .tokenizer import default_tokenizer
from .types import Block, Chunk, Heading

# 标题：'#' 后必须跟空白，标题文字取到行尾（(.+?) 必须配结尾锚点，否则只匹配 1 个字符）
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Markdown 表格分隔行：| --- | :---: | ---: |
SEP_CELL = re.compile(r"^\s*:?-{1,}:?\s*$")
# 句子边界：中英文句末标点后（可跟空白）或换行
SENTENCE_PATTERN = re.compile(r"(?<=[。！？；.!?;])\s*|\n+")
# PDF 页标记：loader 在每页前插入 \n\n[[page:n]]\n
PAGE_PATTERN = re.compile(r"^\[\[page:(\d+)\]\]$")


class Chunker:
    """按 结构 -> 段落 -> token 三阶段切分。"""

    def __init__(
        self,
        token_counter: Callable[[str], int] = default_tokenizer,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap 必须满足 0 <= overlap < chunk_size")
        self.counter: Callable = token_counter
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------ 对外入口
    def split(self, doc_id: str, text: str, metadata: dict[str, Any] | None = None) -> list[Chunk]:
        """把一篇文档切成 Chunk 列表。

        metadata 可传 {"source": ..., "title": ...} 等文档级信息，会复制进每个 chunk。
        """
        if not text or not text.strip():
            return []
        blocks = self._split_by_structure(text)
        blocks = self._split_by_paragraph(blocks)
        return self._split_by_token(doc_id, blocks, metadata)

    # ------------------------------------------------------------------ 1. 结构
    def _split_by_structure(self, text: str) -> list[Block]:
        """
        按 MD 的结构划分：提取 # 标题（维护 breadcrumb 作为 section），
        原样保留 table 和 code，剥离 [[page:n]] 并记录到 block.page。
        """
        lines = text.splitlines()
        blocks: list[Block] = []
        breadcrumb: list[Heading] = []
        section = ""
        page: int | None = None
        i = 0
        n = len(lines)

        def add(kind: str, body: str, *, atomic: bool = False, level: int = 0) -> None:
            blocks.append(Block(kind=kind, text=body, level=level, section=section, page=page, atomic=atomic))

        while i < n:
            line = lines[i]

            # 1) 代码围栏：一直收到配对的闭围栏（没有则收到文末），内部不解析标题/表格
            if line.lstrip().startswith("```"):
                buf = [line]
                i += 1
                while i < n:
                    buf.append(lines[i])
                    if lines[i].strip().startswith("```"):
                        i += 1
                        break
                    i += 1
                add("code", "\n".join(buf), atomic=True)
                continue

            # 2) 页标记：只更新当前页，不进入正文
            m = PAGE_PATTERN.match(line.strip())
            if m:
                page = int(m.group(1))
                i += 1
                continue

            # 3) 标题：先弹掉同/更深的层级，再入栈
            m = HEADING_PATTERN.match(line)
            if m:
                level = len(m.group(1))
                while breadcrumb and breadcrumb[-1].level >= level:
                    breadcrumb.pop()
                breadcrumb.append(Heading(level=level, text=m.group(2).strip()))
                section = " > ".join(h.text for h in breadcrumb)
                add("heading", line.strip(), atomic=True, level=level)
                i += 1
                continue

            # 4) 表格：当前行 + 下一行是分隔行，再连续收 | 开头的行；分隔行必须保留
            if (
                line.lstrip().startswith("|")
                and i + 1 < n
                and self._is_separator_row(lines[i + 1])
            ):
                buf = [line, lines[i + 1]]
                i += 2
                while i < n and lines[i].lstrip().startswith("|"):
                    buf.append(lines[i])
                    i += 1
                add("table", "\n".join(buf), atomic=True)
                continue

            # 5) 空行
            if not line.strip():
                i += 1
                continue

            # 6) 普通段落：连续非空、非结构行组成一个 paragraph
            buf = [line]
            i += 1
            while i < n:
                nxt = lines[i]
                if (
                    not nxt.strip()
                    or HEADING_PATTERN.match(nxt)
                    or nxt.lstrip().startswith("```")
                    or PAGE_PATTERN.match(nxt.strip())
                    or (
                        nxt.lstrip().startswith("|")
                        and i + 1 < n
                        and self._is_separator_row(lines[i + 1])
                    )
                ):
                    break
                buf.append(nxt)
                i += 1
            add("paragraph", "\n".join(buf))

        return blocks

    @staticmethod
    def _is_separator_row(s: str) -> bool:
        """判断是否是 Markdown 表格分隔行，如 | --- | :---: | ---: |"""
        s = s.strip()
        if not s:
            return False
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        cells = s.split("|")
        return len(cells) >= 1 and all(SEP_CELL.match(c) for c in cells)

    # ------------------------------------------------------------------ 2. 段落 / 句子
    @staticmethod
    def _split_by_paragraph(blocks: list[Block]) -> list[Block]:
        """把 paragraph 细分成句子块（atomic=False）；heading / table / code 原样透传。"""
        out: list[Block] = []
        for block in blocks:
            if block.kind != "paragraph":
                out.append(block)
                continue
            for sentence in SENTENCE_PATTERN.split(block.text):
                sentence = sentence.strip()
                if sentence:
                    out.append(
                        Block(
                            kind="sentence",
                            text=sentence,
                            section=block.section,
                            page=block.page,
                            atomic=False,
                        )
                    )
        return out

    # ------------------------------------------------------------------ 3. token 预算
    def _split_by_token(
        self,
        doc_id: str,
        blocks: list[Block],
        metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:

        base = dict(metadata or {})
        chunks: list[Chunk] = []
        buf: list[Block] = []
        fresh = False  # buf 里是否有新内容；False 时 buf 只是上一块带过来的 overlap 尾巴

        def join(units: list[Block]) -> str:
            return self._join(units)

        def only_headings(units: list[Block]) -> bool:
            return all(u.kind == "heading" for u in units)

        def page_of(units: list[Block]) -> int | None:
            for u in units:
                if u.kind != "heading":
                    return u.page
            return units[0].page if units else None

        def emit(units: list[Block], oversize: bool = False) -> None:
            text = join(units).strip()
            if not text:
                return
            index = len(chunks)
            meta = dict(base)
            meta.update(
                index=index,
                section=units[0].section,
                page=page_of(units),
                token_count=self.counter(text),
                oversize=oversize,
            )
            chunks.append(Chunk(chunk_id=f"{doc_id}::{index}", doc_id=doc_id, text=text, metadata=meta))

        def overlap_tail(units: list[Block]) -> list[Block]:
            """从块尾按完整句子取 overlap；标题/表格/代码不参与滑窗。"""
            if self.chunk_overlap <= 0:
                return []
            tail: list[Block] = []
            for u in reversed(units):
                if u.kind in ("heading", "table", "code"):
                    break
                cand = [u] + tail
                if self.counter(join(cand)) > self.chunk_overlap:
                    break
                tail = cand
            return tail

        def flush(carry: bool = True) -> None:
            nonlocal buf, fresh
            if not fresh or not buf:
                buf, fresh = [], False
                return
            emit(buf)
            buf = overlap_tail(buf) if carry else []
            fresh = False

        def fit_prefix_len(text: str, start: int, budget: int) -> int:
            """在 text[start:] 里取最长前缀使 token 数 <= budget（至少 1 个字符）。"""
            lo, hi = 1, len(text) - start
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.counter(text[start:start + mid]) <= budget:
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        def fit_tail(text: str, max_tokens: int) -> str:
            """取 text 最长的后缀，使 token 数 <= max_tokens。"""
            if max_tokens <= 0 or not text:
                return ""
            lo, hi = 0, len(text)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.counter(text[-mid:]) <= max_tokens:
                    lo = mid
                else:
                    hi = mid - 1
            return text[-lo:] if lo else ""

        def emit_long(text: str, template: Block, head: list[Block]) -> None:
            """单个句子超过 chunk_size：按字符硬切成预算内的片段，片间带字符级 overlap，首片合并标题前缀。"""
            nonlocal buf, fresh
            head = list(head)
            if head and self.counter(join(head) + "\n") >= self.chunk_size:
                emit(head)  # 极端：标题本身就占满预算
                head = []
            first_budget = self.chunk_size - (self.counter(join(head) + "\n") if head else 0)
            pos, n = 0, len(text)
            prev = ""
            first = True
            while pos < n:
                prefix = ""
                if first:
                    budget = max(1, first_budget)
                    units_head = head
                else:
                    budget = self.chunk_size
                    prefix = fit_tail(prev, self.chunk_overlap)
                    if prefix:
                        budget = self.chunk_size - self.counter(prefix + "\n")
                        if budget < 1:
                            prefix, budget = "", self.chunk_size
                    units_head = []
                take = fit_prefix_len(text, pos, budget)
                piece = text[pos:pos + take]
                pos += take
                body = (prefix + "\n" + piece) if prefix else piece
                emit(units_head + [
                    Block(kind="sentence", text=body, section=template.section, page=template.page, atomic=False)
                ])
                prev = piece
                first = False
            buf, fresh = [], False

        def append_unit(unit: Block) -> None:
            nonlocal fresh
            if fresh and self.counter(join(buf + [unit])) > self.chunk_size:
                flush(carry=True)
            buf.append(unit)
            # overlap 前缀与新单元拼起来仍超预算时，从最旧的尾巴开始裁
            while len(buf) > 1 and self.counter(join(buf)) > self.chunk_size:
                buf.pop(0)
            fresh = True

        for blk in blocks:
            # ---------- 标题：章节边界，flush 且不 carry，避免上一节尾巴污染下一节
            if blk.kind == "heading":
                if fresh and not only_headings(buf):
                    flush(carry=False)
                elif not fresh:
                    buf = []  # 丢掉上一块带过来但没被消费的 overlap 尾巴
                buf.append(blk)
                fresh = True
                continue

            # ---------- 换页：边界 flush，且不 carry
            if buf and blk.page != page_of(buf):
                if fresh and not only_headings(buf):
                    flush(carry=False)
                elif not fresh:
                    buf = []

            size = self.counter(blk.text)

            # ---------- 表格 / 代码：原子块
            if blk.kind in ("table", "code"):
                if size > self.chunk_size:
                    # 不拆开，整块保留并标记 oversize；带上前面的标题
                    head = buf if (fresh and only_headings(buf)) else []
                    if fresh and not head:
                        flush(carry=False)
                    emit(head + [blk], oversize=True)
                    buf, fresh = [], False
                    continue
                if fresh and only_headings(buf) and self.counter(join(buf + [blk])) > self.chunk_size:
                    # 标题 + 原子块刚好超预算：不产生孤立标题，合并并标 oversize
                    emit(buf + [blk], oversize=True)
                    buf, fresh = [], False
                    continue
                append_unit(blk)
                continue

            # ---------- 单个句子就超过预算：硬切
            if size > self.chunk_size:
                if not fresh:
                    buf = []
                elif not only_headings(buf):
                    flush(carry=False)
                head = buf if (fresh and only_headings(buf)) else []
                buf = []
                emit_long(blk.text, blk, head)
                continue

            # ---------- 标题 + 普通句子超预算：拆句子，首片带标题，避免孤儿标题块
            if fresh and only_headings(buf) and self.counter(join(buf + [blk])) > self.chunk_size:
                emit_long(blk.text, blk, buf)
                continue

            append_unit(blk)

        flush(carry=False)
        return chunks

    @staticmethod
    def _join(units: list[Block]) -> str:
        return "\n".join(u.text.strip("\n") for u in units)


__all__ = ["Chunker"]
__version__ = "0.0.1"
__author__ = "tmt"
__license__ = "MIT"
__title__ = "chunker"
