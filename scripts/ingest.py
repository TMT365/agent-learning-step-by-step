#!/usr/bin/env python
"""RAG 语料入库入口。

把语料目录切块、向量化并落盘成版本化索引。**这是摄取链路的唯一入口**，
离线评测脚本与服务层都通过 ``src/rag/pipeline.py`` 访问索引，避免出现
"评测脚本自己拼一套 loader+chunker+store"导致评测数字与线上行为不一致。

用法::

    python scripts/ingest.py --corpus docs/product
    python scripts/ingest.py --corpus docs/product --embedder hash --backend faiss
    python scripts/ingest.py --corpus docs/product --dry-run
    python scripts/ingest.py --corpus docs/product --prune --keep-versions 2

落盘结构（默认 ``db/rag/<profile>/``）::

    current.json                 当前生效索引指针
    indexes/<index_id>/
        index_meta.json          config_hash 与计数
        chunks.jsonl             唯一真相源
        manifest.json            文档级指纹
        ingest_report.json       本次运行报告
        vector/chroma|faiss/     向量后端产物（可重建）

退出码：0 成功；1 运行期失败（索引损坏、后端不可用等）；2 参数或语料目录错误。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag.errors import IngestError  # noqa: E402
from src.rag.pipeline import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_INDEX_ROOT,
    DEFAULT_PROFILE,
    IngestOptions,
    build_index,
    IngestReport,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ingest.py",
        description="把语料目录切块、向量化并落盘成版本化 RAG 索引",
    )
    parser.add_argument(
        "--corpus",
        required=True,
        help="语料目录（递归展开目录下的 txt/md/pdf/docx/html）",
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help=f"索引 profile 名，决定落盘子目录（默认 {DEFAULT_PROFILE}）",
    )
    parser.add_argument(
        "--backend",
        default="chroma",
        choices=["chroma", "faiss"],
        help="向量后端（默认 chroma）",
    )
    parser.add_argument(
        "--embedder",
        default="bge",
        choices=["bge", "hash"],
        help="嵌入器（默认 bge；hash 为离线兜底，无需下载模型）",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"分块 token 上限（默认 {DEFAULT_CHUNK_SIZE}）",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"分块重叠 token 数（默认 {DEFAULT_CHUNK_OVERLAP}）",
    )
    parser.add_argument(
        "--index-root",
        default=DEFAULT_INDEX_ROOT,
        help=f"索引根目录（默认 {DEFAULT_INDEX_ROOT}）",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="忽略已有索引，强制整库重建到新的版本目录",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="清理未被 current.json 引用的旧索引目录",
    )
    parser.add_argument(
        "--keep-versions",
        type=int,
        default=2,
        help="--prune 时保留的索引版本数（默认 2）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只做差异扫描并打印计划，不写任何文件",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="以 JSON 输出本次运行报告",
    )
    return parser


def _print_report(report:IngestReport) -> None:
    print("=== RAG 入库报告 ===")
    print(f"语料目录   : {report.corpus_root}")
    print(f"profile    : {report.profile}")
    print(f"索引目录   : {report.index_dir or '(未创建)'}")
    print(f"index_id   : {report.index_id or '(未创建)'}")
    print(f"config_hash: {report.config_hash[:16]}...")
    print(f"运行模式   : {report.mode}")
    if report.rebuilt_reason:
        print(f"重建原因   : {report.rebuilt_reason}")
    print(
        "文档       : "
        f"共 {report.documents_total} | "
        f"新增 {len(report.added)} | "
        f"更新 {len(report.updated)} | "
        f"未变 {len(report.unchanged)} | "
        f"删除 {len(report.removed)}"
    )
    for label, items in (
        ("新增", report.added),
        ("更新", report.updated),
        ("删除", report.removed),
    ):
        for item in items[:20]:
            print(f"  [{label}] {item}")
        if len(items) > 20:
            print(f"  [{label}] ... 其余 {len(items) - 20} 条省略")
    print(
        "chunk      : "
        f"共 {report.chunks_total} | "
        f"新增 {report.chunks_added} | "
        f"更新 {report.chunks_updated} | "
        f"删除 {report.chunks_removed}"
    )
    if report.skipped:
        print(f"跳过文件   : {len(report.skipped)}")
        for path, reason in report.skipped[:20]:
            print(f"  [跳过] {path}: {reason}")
    if report.invalid_paths:
        print(f"非法路径   : {len(report.invalid_paths)}")
        for path in report.invalid_paths[:20]:
            print(f"  [非法] {path}")
    if report.symlinked_files:
        print(f"软链文件   : {len(report.symlinked_files)}")
        for item in report.symlinked_files[:20]:
            print(f"  [软链文件] {item.get('relpath', '')} -> {item.get('target', '')}")
        if len(report.symlinked_files) > 20:
            print(f"  [软链文件] ... 其余 {len(report.symlinked_files) - 20} 条省略")
    if report.symlinked_dirs:
        print(f"软链目录   : {len(report.symlinked_dirs)}")
        for item in report.symlinked_dirs[:20]:
            print(f"  [软链目录] {item.get('relpath', '')} -> {item.get('target', '')}")
        if len(report.symlinked_dirs) > 20:
            print(f"  [软链目录] ... 其余 {len(report.symlinked_dirs) - 20} 条省略")
    if report.alias_groups:
        print(f"别名组     : {len(report.alias_groups)}")
        for group in report.alias_groups[:20]:
            print(f"  [同一文件] {' , '.join(group)}")
        if len(report.alias_groups) > 20:
            print(f"  [同一文件] ... 其余 {len(report.alias_groups) - 20} 组省略")
    if report.duplicate_groups:
        print(f"重复内容   : {len(report.duplicate_groups)}")
        for group in report.duplicate_groups[:20]:
            print(f"  [内容相同] {' , '.join(group)}")
        if len(report.duplicate_groups) > 20:
            print(f"  [内容相同] ... 其余 {len(report.duplicate_groups) - 20} 组省略")
    if report.pruned_dirs:
        print(f"已清理旧索引: {', '.join(report.pruned_dirs)}")
    print(f"耗时       : {report.elapsed_ms:.0f} ms")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    corpus = os.path.abspath(os.path.expanduser(args.corpus))
    if not os.path.exists(corpus):
        print(f"[错误] 语料目录不存在: {corpus}", file=sys.stderr)
        return 2
    if not os.path.isdir(corpus):
        print(f"[错误] 语料路径不是目录: {corpus}", file=sys.stderr)
        return 2

    index_root = os.path.abspath(os.path.expanduser(args.index_root))
    if index_root == corpus or Path(index_root).is_relative_to(corpus):
        print(
            f"[错误] 索引目录不能位于语料目录内部: {index_root} 位于 {corpus} 之下",
            file=sys.stderr,
        )
        return 2

    options = IngestOptions(
        profile=args.profile,
        backend=args.backend,
        embedder=args.embedder,
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
        index_root=args.index_root,
        rebuild=args.rebuild,
        prune=args.prune,
        dry_run=args.dry_run,
        keep_versions=args.keep_versions,
    )

    try:
        report = build_index(corpus, options)
    except IngestError as exc:
        print(f"[错误] 入库失败: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 —— 入口兜底，避免裸 traceback
        print(f"[错误] 入库异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
