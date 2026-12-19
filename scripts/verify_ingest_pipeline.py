#!/usr/bin/env python
"""RAG 摄取流水线（scripts/ingest.py + src/rag/pipeline.py）的入口级验收。

验收分四层，全部使用**真实进程**跑 ``scripts/ingest.py``，以退出码为准：

    A. 参数与语料校验：目录不存在 / 路径不是目录 / 索引目录落在语料内 → 退出码 2
    B. 落盘契约：current.json、chunks.jsonl、index_meta.json、manifest.json 齐备，
        向量库条目数与 chunk 数一致，BM25 由 chunks.jsonl 重建
    C. 幂等与增量：重复入库不重算、内容变更进 updated、文档删除进 removed
    D. 版本化与重建：配置变化换目录、旧版本可回滚、--prune 清理旧目录、--dry-run 不写盘

退出码：0 全部通过；1 存在失败项。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

INGEST = REPO_ROOT / "scripts" / "ingest.py"

FAILED: list[str] = []


def check(name: str, cond: bool, extra: str = "") -> bool:
    print(("PASS  " if cond else "FAIL  ") + name + (f"   | {extra}" if extra else ""))
    if not cond:
        FAILED.append(name)
    return bool(cond)


def run_ingest(corpus: Path, index_root: Path, *extra: str) -> tuple[int, dict | None, str]:
    """跑一次入库脚本，返回 (退出码, 报告 JSON, 原始输出)。"""
    cmd = [
        sys.executable,
        str(INGEST),
        "--corpus",
        str(corpus),
        "--index-root",
        str(index_root),
        "--embedder",
        "hash",
        "--backend",
        "faiss",
        "--json",
        *extra,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    report = None
    if proc.returncode == 0:
        try:
            report = json.loads(proc.stdout)
        except json.JSONDecodeError:
            report = None
    return proc.returncode, report, (proc.stdout or "") + (proc.stderr or "")


def index_dirs(index_root: Path) -> list[Path]:
    indexes = index_root / "product" / "indexes"
    if not indexes.is_dir():
        return []
    return sorted(p for p in indexes.iterdir() if p.is_dir())


def current_pointer(index_root: Path) -> dict:
    pointer = index_root / "product" / "current.json"
    if not pointer.is_file():
        return {}
    return json.loads(pointer.read_text(encoding="utf-8"))


def write_corpus(corpus: Path) -> None:
    corpus.mkdir(parents=True, exist_ok=True)
    (corpus / "a.md").write_text(
        "# 检索增强生成\n\nRAG 把用户问题编码成向量，从向量库召回相关片段再交给大模型生成答案。\n",
        encoding="utf-8",
    )
    (corpus / "sub").mkdir(exist_ok=True)
    (corpus / "sub" / "b.txt").write_text(
        "Faiss 使用 IndexFlatIP 做精确内积检索，适合小规模语料。\n", encoding="utf-8"
    )
    (corpus / "c.md").write_text(
        "# 评测\n\n召回评测常用 Recall@5 与 MRR@10，需要先准备金标集合。\n", encoding="utf-8"
    )


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="rag_ingest_verify_"))
    corpus = tmp / "corpus"
    index_root = tmp / "db"
    try:
        # ---------- A. 参数与语料校验 ----------
        code, _, _ = run_ingest(tmp / "not_exists", index_root)
        check("A1 语料目录不存在时退出码为 2", code == 2, f"exit={code}")

        a_file = tmp / "a_file.md"
        a_file.write_text("x", encoding="utf-8")
        code, _, _ = run_ingest(a_file, index_root)
        check("A2 语料路径不是目录时退出码为 2", code == 2, f"exit={code}")

        write_corpus(corpus)
        code, _, out = run_ingest(corpus, corpus / "inner_db")
        check("A3 索引目录落在语料内时退出码为 2", code == 2, out.strip()[-120:])

        # ---------- B. 落盘契约 ----------
        code, report, out = run_ingest(corpus, index_root)
        check("B1 首次入库退出码为 0", code == 0, out.strip()[-200:])
        if not check("B2 首次入库返回机器可读报告", report is not None):
            return 1

        profile_root = index_root / "product"
        check(
            "B3 current.json / index_meta.json / manifest.json / chunks.jsonl 齐备",
            all(
                (profile_root / name).is_file()
                for name in ("current.json",)
            )
            and all(
                (index_dirs(index_root)[0] / name).is_file()
                for name in ("index_meta.json", "manifest.json", "chunks.jsonl")
            ),
        )

        chunks_path = index_dirs(index_root)[0] / "chunks.jsonl"
        lines = [ln for ln in chunks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        check("B4 chunks.jsonl 行数与报告 chunk 数一致", len(lines) == report["chunks_total"],
              f"lines={len(lines)} report={report['chunks_total']}")

        parsed = [json.loads(ln) for ln in lines]
        check(
            "B5 每行 chunk 含 doc_id / chunk_id / relpath",
            all(p.get("doc_id") and p.get("chunk_id") and p.get("metadata", {}).get("relpath") for p in parsed),
        )
        check(
            "B6 relpath 相对语料根且使用 POSIX 分隔符",
            {p["metadata"]["relpath"] for p in parsed} == {"a.md", "c.md", "sub/b.txt"},
            str(sorted(p["metadata"]["relpath"] for p in parsed)),
        )

        pointer = current_pointer(index_root)
        check(
            "B7 current.json 指向存在的索引目录",
            bool(pointer.get("index_id")) and (profile_root / str(pointer.get("dir"))).is_dir(),
            json.dumps(pointer, ensure_ascii=False),
        )

        from src.rag.pipeline import open_index  # 延迟导入，避免路径问题

        bundle = open_index(index_root=index_root, profile="product")
        check(
            "B8 向量库条目数与 chunk 数一致",
            bundle.vector_store.count() == bundle.count() == len(lines),
            f"vector={bundle.vector_store.count()} chunks={bundle.count()}",
        )
        sparse_hits = bundle.search("评测 Recall MRR", top_k=3, mode="sparse")
        check(
            "B9 BM25 由 chunks.jsonl 重建并能命中",
            len(sparse_hits) > 0 and any(h.chunk.metadata.get("relpath") == "c.md" for h in sparse_hits),
            str([h.chunk.metadata.get("relpath") for h in sparse_hits]),
        )
        hybrid_hits = bundle.search("向量检索", top_k=3, mode="hybrid")
        check(
            "B10 hybrid 检索返回结果且按分数降序",
            len(hybrid_hits) > 0
            and all(
                hybrid_hits[i].score >= hybrid_hits[i + 1].score for i in range(len(hybrid_hits) - 1)
            ),
            str([round(h.score, 4) for h in hybrid_hits]),
        )

        # ---------- C. 幂等与增量 ----------
        before = chunks_path.read_bytes()
        code, report2, out = run_ingest(corpus, index_root)
        check("C1 重复入库退出码为 0", code == 0, out.strip()[-200:])
        check(
            "C2 重复入库走增量且无新增/更新",
            report2 and report2["mode"] == "incremental" and not report2["added"] and not report2["updated"],
            json.dumps({k: report2[k] for k in ("mode", "added", "updated", "unchanged")}, ensure_ascii=False)
            if report2
            else "no report",
        )
        after = chunks_path.read_bytes()
        check("C3 重复入库后 chunks.jsonl 逐字节一致", before == after)

        (corpus / "a.md").write_text(
            "# 检索增强生成\n\nRAG 召回相关片段后交给大模型生成答案。RRF 融合只用名次不用原始分值。\n",
            encoding="utf-8",
        )
        code, report3, out = run_ingest(corpus, index_root)
        check(
            "C4 内容变更的文档进入 updated",
            code == 0 and report3 and "a.md" in report3["updated"],
            json.dumps(report3.get("updated"), ensure_ascii=False) if report3 else out[-200:],
        )

        (corpus / "d.md").write_text("# 新文档\n\n新增一篇介绍混合检索的文档。\n", encoding="utf-8")
        code, report4, out = run_ingest(corpus, index_root)
        check(
            "C5 新增文档进入 added",
            code == 0 and report4 and "d.md" in report4["added"],
            json.dumps(report4.get("added"), ensure_ascii=False) if report4 else out[-200:],
        )

        (corpus / "c.md").unlink()
        code, report5, out = run_ingest(corpus, index_root)
        check(
            "C6 删除的文档进入 removed 且 chunk 数减少",
            code == 0 and report5 and "c.md" in report5["removed"] and report5["chunks_total"] < report4["chunks_total"],
            json.dumps(
                {k: report5[k] for k in ("removed", "chunks_total")}, ensure_ascii=False
            )
            if report5
            else out[-200:],
        )
        bundle2 = open_index(index_root=index_root, profile="product")
        check(
            "C7 删除后索引里不再有该文档的 chunk",
            bundle2.doc_id_for_relpath("c.md") is None
            and all(c.metadata.get("relpath") != "c.md" for c in bundle2.chunks),
        )

        # ---------- D. 版本化与重建 ----------
        dirs_before = len(index_dirs(index_root))
        code, report6, out = run_ingest(corpus, index_root, "--chunk-size", "200")
        check(
            "D1 配置变化时落到新的版本目录",
            code == 0 and report6 and len(index_dirs(index_root)) == dirs_before + 1,
            f"dirs {dirs_before} -> {len(index_dirs(index_root))}",
        )
        check(
            "D2 config_hash 随配置变化",
            bool(report6) and report6["config_hash"] != report5["config_hash"],
        )
        old_dir = index_dirs(index_root)[0]
        check("D3 旧版本目录保留（可回滚）", old_dir.is_dir(), str(old_dir))
        try:
            old_bundle = open_index(index_dir=old_dir)
            check("D4 旧版本索引仍可打开", old_bundle.count() > 0, f"chunks={old_bundle.count()}")
        except Exception as exc:  # noqa: BLE001
            check("D4 旧版本索引仍可打开", False, f"{type(exc).__name__}: {exc}")

        code, report7, out = run_ingest(corpus, index_root, "--chunk-size", "200", "--rebuild")
        check(
            "D5 --rebuild 生成新版本目录",
            code == 0 and report7 and report7["mode"] == "full" and len(index_dirs(index_root)) == dirs_before + 2,
            f"dirs={len(index_dirs(index_root))}",
        )

        code, report8, out = run_ingest(corpus, index_root, "--chunk-size", "200", "--prune", "--keep-versions", "1")
        check(
            "D6 --prune 清理旧版本目录",
            code == 0 and report8 and len(index_dirs(index_root)) == 1,
            f"dirs={len(index_dirs(index_root))} pruned={report8.get('pruned_dirs') if report8 else None}",
        )

        # ---------- E. dry-run ----------
        dirs_before = len(index_dirs(index_root))
        pointer_before = current_pointer(index_root)
        chunks_before = (index_dirs(index_root)[0] / "chunks.jsonl").read_bytes()
        code, report9, out = run_ingest(corpus, index_root, "--chunk-size", "200", "--dry-run")
        check(
            "E1 --dry-run 退出码为 0 且不写盘",
            code == 0
            and len(index_dirs(index_root)) == dirs_before
            and current_pointer(index_root) == pointer_before
            and (index_dirs(index_root)[0] / "chunks.jsonl").read_bytes() == chunks_before,
            f"dirs={len(index_dirs(index_root))}",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    if FAILED:
        print(f"失败 {len(FAILED)} 项：")
        for name in FAILED:
            print(f"  - {name}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
