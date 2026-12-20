"""RAG 摄取流水线：构建、打开与增量维护落盘索引。

本模块是摄取链路的**唯一实现入口**。``scripts/ingest.py``、离线评测脚本与未来的
服务层都通过 :func:`build_index` / :func:`open_index` 访问索引，避免出现
"评测脚本自己拼一套 loader+chunker+store"导致评测数字与线上行为不一致的问题。

落盘契约（``db/rag/<profile>/``）::

    current.json              当前生效索引的指针
    staging/<pid>-<ts>/       构建中的临时目录，只放 JSON 产物
    indexes/<index_id>/
        index_meta.json       配置指纹（config_hash）与计数
        chunks.jsonl          唯一真相源：一行一个 chunk
        manifest.json         文档级指纹，驱动增量更新与 GC
        ingest_report.json    本次运行报告（机器可读）
        vector/chroma|faiss/  向量后端产物

设计要点：

1. ``chunks.jsonl`` 是唯一真相源。BM25 不落盘，打开索引时由它重建；向量后端
   是可重建的派生产物，计数与 chunk 数不一致时**显式报错**并触发整库重建。
2. ``index_id`` 由 ``config_hash`` 决定。换 embedding 模型 / 换 chunk 参数 /
   换 tokenizer 会落到新的版本目录，旧索引保留可回滚。
3. 相同配置下的日常运行走增量路径：按 manifest 的 sha256 比对，未变文档不重切分、
   不重算向量。
4. 失败不静默降级：配置不一致时禁止在旧库上原地增量，避免造出维度不同、
   chunk 边界不同的混合库。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .bm25 import BM25Index
from .chunker import Chunker
from .embedder import BGE_QUERY_PREFIX, DEFAULT_BGE_MODEL, BgeEmbedder, HashEmbedder
from .errors import IngestError
from .loader import DocumentLoader, lexical_relpath
from .store import ChromaDBVectorStore, FaissVectorStore
from .tokenizer import default_tokenizer
from .types import Chunk, ScoredChunk

#: v2: relpath 改为词法计算（不再解析软链），manifest 新增 anomalies 段。
#: v3: doc_id 改为相对语料根的 relpath 摘要（不再含绝对路径），换机器/换目录
#:     （相对布局不变）doc_id 保持不变。v2 的 doc_id 与 chunk_id 里嵌着绝对路径，
#:     新机器上旧金标里的 chunk_id 永远对不上；语义变了必须换版本号 →
#:     新索引目录，旧索引保留可回滚。
#:     同一个 (relpath, index) 在新旧版本下会解析到同一个 chunk（chunk_id 变了）。
SCHEMA_VERSION = 3

DEFAULT_INDEX_ROOT = "db/rag"
DEFAULT_PROFILE = "product"
DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 60

CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"
META_FILE = "index_meta.json"
REPORT_FILE = "ingest_report.json"
CURRENT_FILE = "current.json"

CHROMA_COLLECTION = "rag_chunks"

#: 检索融合的默认候选数（dense / sparse 各取这么多再融合）
DEFAULT_CANDIDATE_K = 50
#: RRF 平滑常数，只用名次不用分值加权
DEFAULT_RRF_K = 60

_EMBEDDER_SPECS: dict[str, dict[str, Any]] = {
    "bge": {
        "kind": "bge",
        "model": DEFAULT_BGE_MODEL,
        "dim": 512,
        "query_prefix": BGE_QUERY_PREFIX,
    },
    "hash": {
        "kind": "hash",
        "model": "hash",
        "dim": 256,
        "query_prefix": "",
    },
}

_BACKENDS = ("chroma", "faiss")


# --------------------------------------------------------------------- 基础工具
def _canonical_json(payload: Any) -> str:
    """稳定序列化：键排序、无多余空白、保留中文。"""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _atomic_write_text(path: Path, text: str) -> None:
    """同目录临时文件 + os.replace，保证读者永远看不到写了一半的内容。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IngestError(f"无法读取 JSON 文件 {path}: {exc}") from exc


def _detect_tokenizer_kind(counter: Any) -> str:
    """识别实际生效的 tokenizer：hf / tiktoken / custom。

    tokenizer.py 在本机没有 HF 缓存时会静默回退 tiktoken，两者的切分边界不同，
    因此必须进 config_hash，不能让它悄悄改变索引内容。
    """
    if getattr(counter, "_hf", None) is not None:
        return "hf"
    if getattr(counter, "_tiktoken", None) is not None:
        return "tiktoken"
    return "custom"


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_path(source: str, root: Path) -> str:
    """相对语料根的 POSIX 路径；语料外的路径退化成文件名。

    与 loader 派生 doc_id 用的是同一个 lexical_relpath（**词法**相对化，
    不解析软链），保证 manifest 的 relpath 与 doc_id 的输入是同一个坐标：
    软链 links/guide.md 与它的目标 real/guide.md 是两条独立语料条目，
    关系由 anomalies 段的 alias_groups 显式记录。
    """
    try:
        rel = lexical_relpath(source, str(root))
    except (ValueError, OSError):
        return Path(source).name
    if rel == os.curdir or rel == os.pardir or rel.startswith(os.pardir + "/"):
        # 词法上就落在语料根之外（正常扫描不会发生，属于兜底）
        return Path(source).name
    return rel


def _chunk_sort_key(chunk: Chunk) -> tuple[str, int]:
    index = chunk.metadata.get("index", 0)
    try:
        index = int(index)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        index = 0
    return (chunk.doc_id, index)


def _chunk_to_dict(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "text": chunk.text,
        "metadata": dict(chunk.metadata),
    }


def _chunk_from_dict(payload: dict[str, Any]) -> Chunk:
    try:
        chunk_id = payload["chunk_id"]
        doc_id = payload["doc_id"]
    except KeyError as exc:
        raise IngestError(f"chunks.jsonl 记录缺少字段: {exc}") from exc
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=payload.get("text", ""),
        metadata=dict(payload.get("metadata") or {}),
    )


def _dump_chunks(chunks: Sequence[Chunk]) -> str:
    """序列化成 JSONL。相同输入必须得到逐字节一致的结果。"""
    return "".join(_canonical_json(_chunk_to_dict(chunk)) + "\n" for chunk in chunks)


def _load_chunks(path: Path) -> list[Chunk]:
    if not path.is_file():
        raise IngestError(f"索引缺少 {path.name}: {path}")
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IngestError(f"{path.name} 第 {line_no} 行不是合法 JSON: {exc}") from exc
            chunks.append(_chunk_from_dict(payload))
    return chunks


# --------------------------------------------------------------------- 配置与选项
@dataclass(frozen=True)
class IndexConfig:
    """决定索引内容的一切配置。任一字段变化都必须换索引目录。"""

    corpus_root: str
    profile: str
    backend: str
    embedder_kind: str
    embedder_model: str
    embedder_dim: int
    query_prefix: str
    chunk_size: int
    chunk_overlap: int
    tokenizer_model: str
    tokenizer_kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "corpus_root": self.corpus_root,
            "profile": self.profile,
            "backend": self.backend,
            "embedder": {
                "kind": self.embedder_kind,
                "model": self.embedder_model,
                "dim": self.embedder_dim,
                "query_prefix": self.query_prefix,
            },
            "chunker": {
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
            },
            "tokenizer": {
                "model": self.tokenizer_model,
                "kind": self.tokenizer_kind,
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "IndexConfig":
        embedder = payload.get("embedder") or {}
        chunker = payload.get("chunker") or {}
        tokenizer = payload.get("tokenizer") or {}
        return cls(
            corpus_root=payload.get("corpus_root", ""),
            profile=payload.get("profile", DEFAULT_PROFILE),
            backend=payload.get("backend", "chroma"),
            embedder_kind=embedder.get("kind", "hash"),
            embedder_model=embedder.get("model", "hash"),
            embedder_dim=int(embedder.get("dim", 256)),
            query_prefix=embedder.get("query_prefix", ""),
            chunk_size=int(chunker.get("chunk_size", DEFAULT_CHUNK_SIZE)),
            chunk_overlap=int(chunker.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP)),
            tokenizer_model=tokenizer.get("model", "custom"),
            tokenizer_kind=tokenizer.get("kind", "custom"),
        )

    @property
    def config_hash(self) -> str:
        payload = _canonical_json(self.to_dict())
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class IngestOptions:
    """入库参数。CLI 与评测脚本共用同一份语义。"""

    profile: str = DEFAULT_PROFILE
    backend: str = "chroma"
    embedder: str = "bge"
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    index_root: str | None = None
    rebuild: bool = False
    prune: bool = False
    dry_run: bool = False
    keep_versions: int = 2


@dataclass
class IngestReport:
    """一次入库运行的机器可读报告。"""

    profile: str
    index_id: str
    index_dir: str
    config_hash: str
    corpus_root: str
    mode: str = "full"  # full | incremental | dry-run
    documents_total: int = 0
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks_total: int = 0
    chunks_added: int = 0
    chunks_updated: int = 0
    chunks_removed: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    invalid_paths: list[str] = field(default_factory=list)
    #: 语料里的软链文件（软链目标的内容仍会进索引，只是要显式告知）
    symlinked_files: list[dict[str, Any]] = field(default_factory=list)
    #: 语料里的软链目录（os.walk 不跟随，里面的文件**没有**进索引）
    symlinked_dirs: list[dict[str, Any]] = field(default_factory=list)
    #: 多个 relpath 指向同一个物理文件（软链或硬链接）
    alias_groups: list[list[str]] = field(default_factory=list)
    #: 内容逐字节相同的不同物理文件
    duplicate_groups: list[list[str]] = field(default_factory=list)
    elapsed_ms: float = 0.0
    rebuilt_reason: str | None = None
    pruned_dirs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "index_id": self.index_id,
            "index_dir": self.index_dir,
            "config_hash": self.config_hash,
            "corpus_root": self.corpus_root,
            "mode": self.mode,
            "documents_total": self.documents_total,
            "added": list(self.added),
            "updated": list(self.updated),
            "unchanged": list(self.unchanged),
            "removed": list(self.removed),
            "chunks_total": self.chunks_total,
            "chunks_added": self.chunks_added,
            "chunks_updated": self.chunks_updated,
            "chunks_removed": self.chunks_removed,
            "skipped": [list(item) for item in self.skipped],
            "invalid_paths": list(self.invalid_paths),
            "symlinked_files": [dict(item) for item in self.symlinked_files],
            "symlinked_dirs": [dict(item) for item in self.symlinked_dirs],
            "alias_groups": [list(group) for group in self.alias_groups],
            "duplicate_groups": [list(group) for group in self.duplicate_groups],
            "elapsed_ms": round(self.elapsed_ms, 3),
            "rebuilt_reason": self.rebuilt_reason,
            "pruned_dirs": list(self.pruned_dirs),
        }


@dataclass
class _ExistingIndex:
    index_id: str
    index_dir: Path
    meta: dict[str, Any]
    manifest: dict[str, Any]
    chunks: list[Chunk]


# --------------------------------------------------------------------- 索引定位
def _profile_paths(index_root: Path, profile: str) -> tuple[Path, Path, Path]:
    profile_root = index_root / profile
    return profile_root, profile_root / "indexes", profile_root / "staging"


def _read_index(index_dir: Path) -> _ExistingIndex | None:
    meta_path = index_dir / META_FILE
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    chunks: list[Chunk] = []
    chunks_path = index_dir / CHUNKS_FILE
    if chunks_path.is_file():
        try:
            chunks = _load_chunks(chunks_path)
        except IngestError:
            return None
    manifest: dict[str, Any] = {}
    manifest_path = index_dir / MANIFEST_FILE
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
    return _ExistingIndex(index_dir.name, index_dir, meta, manifest, chunks)


def _find_index(indexes_dir: Path, config_hash: str) -> _ExistingIndex | None:
    """找出与当前配置匹配、且最新的已有索引。"""
    if not indexes_dir.is_dir():
        return None
    candidates: list[_ExistingIndex] = []
    for child in sorted(indexes_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        existing = _read_index(child)
        if existing is None:
            continue
        if existing.meta.get("config_hash") != config_hash:
            continue
        candidates.append(existing)
    if not candidates:
        return None

    current_path = indexes_dir.parent / CURRENT_FILE
    if current_path.is_file():
        try:
            current = json.loads(current_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            current = {}
        for candidate in candidates:
            if candidate.index_id == current.get("index_id"):
                return candidate

    candidates.sort(
        key=lambda item: (str(item.meta.get("updated_at", "")), item.index_id), reverse=True
    )
    return candidates[0]


def _make_index_id(config_hash: str, generation: int) -> str:
    return f"idx-{config_hash[:12]}-g{generation:03d}"


def _generation_of(index_id: str) -> int:
    """从 ``idx-<hash>-gNNN`` 里取回代数；解析不出来按 0 处理。"""
    marker = "-g"
    if marker not in index_id:
        return 0
    tail = index_id.rsplit(marker, 1)[1]
    try:
        return int(tail)
    except ValueError:
        return 0


def _next_generation(indexes_dir: Path, config_hash: str) -> int:
    prefix = f"idx-{config_hash[:12]}-g"
    generations: list[int] = []
    if indexes_dir.is_dir():
        for child in indexes_dir.iterdir():
            if not child.is_dir() or not child.name.startswith(prefix):
                continue
            try:
                generations.append(int(child.name[len(prefix):]))
            except ValueError:
                continue
    return (max(generations) + 1) if generations else 1


# --------------------------------------------------------------------- 后端装配
def _make_embedder(kind: str) -> Any:
    spec = _EMBEDDER_SPECS[kind]
    if kind == "bge":
        return BgeEmbedder(model_name=spec["model"])
    return HashEmbedder(dim=spec["dim"])


def _vector_dir(index_dir: Path) -> Path:
    return index_dir / "vector"


def _open_backend(config: IndexConfig, index_dir: Path, *, allow_existing: bool) -> Any:
    """打开（必要时创建）向量后端。"""
    vector_dir = _vector_dir(index_dir)
    if config.backend == "chroma":
        vector_dir.mkdir(parents=True, exist_ok=True)
        return ChromaDBVectorStore(
            collection_name=CHROMA_COLLECTION,
            dim=config.embedder_dim,
            persist_path=str(vector_dir / "chroma"),
        )
    if config.backend == "faiss":
        faiss_dir = vector_dir / "faiss"
        if allow_existing and (faiss_dir / "index.faiss").is_file():
            return FaissVectorStore.load(str(faiss_dir))
        faiss_dir.mkdir(parents=True, exist_ok=True)
        return FaissVectorStore(dim=config.embedder_dim)
    raise IngestError(f"未知的向量后端: {config.backend}")


def _persist_backend(store: Any, config: IndexConfig, index_dir: Path) -> None:
    """把后端产物落盘。chroma 自身即持久化；faiss 需要显式导出。"""
    if config.backend == "faiss":
        store.save(str(_vector_dir(index_dir) / "faiss"))


# --------------------------------------------------------------------- 语料扫描
@dataclass
class _CorpusScan:
    """一次语料扫描的原始结果（尚未做异常归类）。"""

    entries: list[dict[str, Any]]
    skipped: list[tuple[str, str]]
    invalid_paths: list[str]
    symlinked_files: list[tuple[str, str]]
    symlinked_dirs: list[tuple[str, str]]


def _scan_corpus(corpus: Path) -> _CorpusScan:
    """扫描语料目录，返回文档条目、跳过原因、非法路径与软链清单。"""
    # 显式传语料根：doc_id 由相对它的词法 relpath 派生，不再嵌绝对路径。
    result = DocumentLoader.load(path=str(corpus), root=str(corpus))
    entries: list[dict[str, Any]] = []
    for doc in result.documents:
        source = str(doc.metadata.get("source") or "")
        exists = bool(source) and os.path.isfile(source)
        entries.append(
            {
                "doc_id": doc.doc_id,
                "relpath": _relative_path(source, corpus) if source else doc.doc_id,
                "source": source,
                "sha256": _file_sha256(source) if exists else "",
                "mtime": float(doc.metadata.get("updated_at") or 0.0),
                "size": os.path.getsize(source) if exists else 0,
                "word_counts": doc.metadata.get("word_counts", 0),
                "doc": doc,
            }
        )
    entries.sort(key=lambda item: item["relpath"])
    _assert_unique_relpaths(entries)
    return _CorpusScan(
        entries=entries,
        skipped=list(result.skipped),
        invalid_paths=list(result.invalid_paths),
        symlinked_files=list(result.symlinked_files),
        symlinked_dirs=list(result.symlinked_dirs),
    )


def _assert_unique_relpaths(entries: list[dict[str, Any]]) -> None:
    """relpath 是金标反查 chunk 的唯一坐标，重复即等于索引自相矛盾。

    正常词法计算不会产生重复（relpath 与语料内的路径一一对应），
    但这条断言是契约护栏：一旦重复，宁可入库失败，也不能让
    ``doc_id_for_relpath`` 静默返回第一条、把金标解析到错的 chunk 上。
    """
    seen: dict[str, str] = {}
    for entry in entries:
        relpath = entry["relpath"]
        source = entry["source"]
        if relpath in seen and seen[relpath] != source:
            raise IngestError(
                f"语料内 relpath 重复: {relpath!r} 同时来自 {seen[relpath]} 与 {source}；"
                "请改名或移除其中一个文件后重新入库"
            )
        seen[relpath] = source


def _alias_key(source: str) -> str:
    """同一物理文件的稳定标识。

    inode 可用时用 ``(st_dev, st_ino)``：软链与它的目标共享 inode（``os.stat``
    会跟随软链），硬链接也共享 inode —— 这正是"同一个文件"的判据。
    inode 不可用（某些文件系统 st_ino 恒为 0）时退到 ``realpath``，
    代价是识别不了硬链接，但软链别名仍能识别。
    """
    try:
        stat_result = os.stat(source)
    except OSError:
        return f"path:{os.path.abspath(source)}"
    if getattr(stat_result, "st_ino", 0):
        return f"ino:{stat_result.st_dev}:{stat_result.st_ino}"
    return f"real:{os.path.realpath(source)}"


def _detect_anomalies(scan: _CorpusScan, corpus: Path) -> dict[str, Any]:
    """归类语料里的三类异常：软链、别名、重复内容。

    三者语义不同，必须分开报：

    - ``symlinked_files`` / ``symlinked_dirs``：路径本身是软链。软链**文件**照常
      进入索引（软链目标的内容就是该文件的内容），但软链**目录**不会被
      ``os.walk`` 深入，里面的文件根本没进索引 —— 不显式上报，用户会以为
      语料被完整收录了。
    - ``alias_groups``：多个 relpath 指向同一个物理文件（软链或硬链接）。
      索引把它们当成两条独立文档，内容重复，检索会重复命中同一段文本。
    - ``duplicate_groups``：不同物理文件内容逐字节相同（sha256 相同）。
      同样会让检索重复命中，且金标按 relpath 反查时容易张冠李戴。

    排序全部按 relpath，保证同一语料多次入库产出逐字节一致。
    """
    facts = [
        (entry["relpath"], str(entry.get("sha256") or ""), _alias_key(entry["source"]))
        for entry in scan.entries
    ]

    by_alias: dict[str, list[str]] = {}
    for relpath, _digest, key in facts:
        by_alias.setdefault(key, []).append(relpath)
    alias_groups: list[list[str]] = []
    for paths in by_alias.values():
        paths = sorted(paths)
        if len(paths) >= 2:
            alias_groups.append(paths)
    alias_groups.sort()

    by_digest: dict[str, list[tuple[str, str]]] = {}
    for relpath, digest, key in facts:
        if not digest:
            continue
        by_digest.setdefault(digest, []).append((relpath, key))
    duplicate_groups: list[list[str]] = []
    for members in by_digest.values():
        if len(members) < 2:
            continue
        # 同一 alias_key 说明是同一个文件的多个路径，那是别名不是重复内容
        if len({key for _relpath, key in members}) < 2:
            continue
        duplicate_groups.append([relpath for relpath, _key in members])
    duplicate_groups.sort()

    symlinked_files = [
        {"relpath": _relative_path(path, corpus), "target": target}
        for path, target in scan.symlinked_files
    ]
    symlinked_files.sort(key=lambda item: item["relpath"])
    symlinked_dirs = [
        {"relpath": _relative_path(path, corpus), "target": target}
        for path, target in scan.symlinked_dirs
    ]
    symlinked_dirs.sort(key=lambda item: item["relpath"])

    return {
        "symlinked_files": symlinked_files,
        "symlinked_dirs": symlinked_dirs,
        "alias_groups": alias_groups,
        "duplicate_groups": duplicate_groups,
    }


def _manifest_entry(entry: dict[str, Any], chunk_count: int) -> dict[str, Any]:
    return {
        "doc_id": entry["doc_id"],
        "relpath": entry["relpath"],
        "source": entry["source"],
        "sha256": entry["sha256"],
        "mtime": entry["mtime"],
        "size": entry["size"],
        "word_counts": entry["word_counts"],
        "chunk_count": chunk_count,
    }


def _chunk_document(entry: dict[str, Any], chunker: Chunker) -> list[Chunk]:
    """切分一篇文档，并给 chunk metadata 追加 relpath。

    relpath 是相对语料根的 POSIX 路径，不依赖绝对路径哈希，因此语料目录整体
    搬迁后仍可用来定位 chunk（金标标注依赖它）。
    """
    doc = entry["doc"]
    metadata = dict(doc.metadata)
    metadata["relpath"] = entry["relpath"]
    return chunker.split(doc.doc_id, doc.text, metadata)


# --------------------------------------------------------------------- 完整性检查
def _check_integrity(existing: _ExistingIndex, config: IndexConfig) -> str | None:
    """返回问题描述；索引健康返回 None。"""
    if existing.meta.get("config_hash") != config.config_hash:
        return "config_hash_mismatch"
    documents = (existing.manifest or {}).get("documents", {})
    declared = sum(int(doc.get("chunk_count", 0)) for doc in documents.values())
    if declared != len(existing.chunks):
        return "manifest_chunk_count_mismatch"
    try:
        store = _open_backend(config, existing.index_dir, allow_existing=True)
        count = store.count()
    except Exception:  # noqa: BLE001 —— 后端不可读等同于索引不可用
        return "vector_backend_unavailable"
    if count != len(existing.chunks):
        return "vector_count_mismatch"
    return None


# --------------------------------------------------------------------- 入库主流程
def _validate_options(options: IngestOptions) -> None:
    if options.backend not in _BACKENDS:
        raise IngestError(f"未知的向量后端: {options.backend}（可选: {', '.join(_BACKENDS)}）")
    if options.embedder not in _EMBEDDER_SPECS:
        raise IngestError(
            f"未知的嵌入器: {options.embedder}（可选: {', '.join(sorted(_EMBEDDER_SPECS))}）"
        )
    if options.chunk_size <= 0:
        raise IngestError("chunk_size 必须大于 0")
    if not 0 <= options.chunk_overlap < options.chunk_size:
        raise IngestError("chunk_overlap 必须满足 0 <= overlap < chunk_size")
    if not options.profile or options.profile.startswith(".") or any(
        sep in options.profile for sep in ("/", "\\", os.sep)
    ):
        raise IngestError(f"非法的 profile 名: {options.profile}")
    if options.keep_versions < 1:
        raise IngestError("keep_versions 必须 >= 1")


def build_index(
    corpus_dir: str,
    options: IngestOptions | None = None,
    *,
    token_counter: Callable[[str], int] | None = None,
) -> IngestReport:
    """构建或增量更新语料索引。

    Args:
        corpus_dir: 语料目录（递归展开；目录内不得包含索引目录）。
        options: 入库参数。
        token_counter: 可选的 token 计数器，默认用模块级 ``default_tokenizer``。
            仅供测试注入，注入时 tokenizer_kind 记为 ``custom``。

    Returns:
        :class:`IngestReport`：本次运行报告。

    Raises:
        IngestError: 参数错误、语料目录错误、索引损坏且无法自愈。
    """
    started = time.perf_counter()
    options = options or IngestOptions()
    _validate_options(options)

    corpus = Path(corpus_dir).expanduser()
    if not corpus.exists():
        raise IngestError(f"语料目录不存在: {corpus}")
    if not corpus.is_dir():
        raise IngestError(f"语料路径不是目录: {corpus}（ingest 只接受目录）")
    corpus = corpus.resolve()

    index_root = Path(options.index_root or DEFAULT_INDEX_ROOT).expanduser().resolve()
    if index_root == corpus or corpus in index_root.parents:
        raise IngestError(f"索引目录不能位于语料目录内部: {index_root} 位于 {corpus} 之下")

    counter = token_counter or default_tokenizer
    spec = _EMBEDDER_SPECS[options.embedder]
    config = IndexConfig(
        corpus_root=str(corpus),
        profile=options.profile,
        backend=options.backend,
        embedder_kind=spec["kind"],
        embedder_model=spec["model"],
        embedder_dim=int(spec["dim"]),
        query_prefix=str(spec["query_prefix"]),
        chunk_size=options.chunk_size,
        chunk_overlap=options.chunk_overlap,
        tokenizer_model=str(getattr(counter, "model_name", "custom")),
        tokenizer_kind=_detect_tokenizer_kind(counter),
    )
    config_hash = config.config_hash

    profile_root, indexes_dir, staging_root = _profile_paths(index_root, options.profile)
    scan = _scan_corpus(corpus)
    entries = scan.entries
    skipped = scan.skipped
    invalid_paths = scan.invalid_paths
    anomalies = _detect_anomalies(scan, corpus)

    existing = _find_index(indexes_dir, config_hash)
    rebuild_reason: str | None = None
    if existing is None:
        rebuild_reason = "no_matching_index"
    elif options.rebuild:
        rebuild_reason = "rebuild_requested"
    else:
        rebuild_reason = _check_integrity(existing, config)

    old_documents = (existing.manifest if existing else {}).get("documents", {}) or {}
    new_documents = {entry["doc_id"]: entry for entry in entries}

    added = sorted(d for d in new_documents if d not in old_documents)
    updated = sorted(
        d
        for d in new_documents
        if d in old_documents and old_documents[d].get("sha256") != new_documents[d]["sha256"]
    )
    unchanged = sorted(
        d
        for d in new_documents
        if d in old_documents and old_documents[d].get("sha256") == new_documents[d]["sha256"]
    )
    removed = sorted(d for d in old_documents if d not in new_documents)

    if options.dry_run:
        report = IngestReport(
            profile=options.profile,
            index_id=existing.index_id if existing else "",
            index_dir=str(existing.index_dir) if existing else "",
            config_hash=config_hash,
            corpus_root=str(corpus),
            mode="dry-run",
            documents_total=len(new_documents),
            added=[new_documents[d]["relpath"] for d in added],
            updated=[new_documents[d]["relpath"] for d in updated],
            unchanged=[new_documents[d]["relpath"] for d in unchanged],
            removed=[old_documents[d].get("relpath", d) for d in removed],
            chunks_total=len(existing.chunks) if existing else 0,
            skipped=skipped,
            invalid_paths=invalid_paths,
            symlinked_files=list(anomalies["symlinked_files"]),
            symlinked_dirs=list(anomalies["symlinked_dirs"]),
            alias_groups=[list(group) for group in anomalies["alias_groups"]],
            duplicate_groups=[list(group) for group in anomalies["duplicate_groups"]],
            elapsed_ms=(time.perf_counter() - started) * 1000,
            rebuilt_reason=rebuild_reason,
        )
        return report

    indexes_dir.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    if rebuild_reason is not None:
        generation = _next_generation(indexes_dir, config_hash)
        index_id = _make_index_id(config_hash, generation)
        index_dir = indexes_dir / index_id
        mode = "full"
        keep_documents: dict[str, Any] = {}
        kept_chunks: list[Chunk] = []
    else:
        index_id = existing.index_id  # type: ignore[union-attr]
        index_dir = existing.index_dir  # type: ignore[union-attr]
        mode = "incremental"
        keep_documents = dict(old_documents)
        kept_chunks = list(existing.chunks)  # type: ignore[union-attr]

    index_dir.mkdir(parents=True, exist_ok=True)
    staging = staging_root / f"{os.getpid()}-{int(time.time() * 1000)}"
    staging.mkdir(parents=True, exist_ok=True)

    try:
        chunker = Chunker(
            token_counter=counter,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

        if mode == "full":
            # 全量重建：目标目录是全新的版本目录，直接就地建向量库
            store = _open_backend(config, index_dir, allow_existing=False)
            all_chunks: list[Chunk] = []
            for entry in entries:
                all_chunks.extend(_chunk_document(entry, chunker))
            all_chunks.sort(key=_chunk_sort_key)
            if all_chunks:
                embedder = _make_embedder(config.embedder_kind)
                if int(embedder.dim) != config.embedder_dim:
                    raise IngestError(
                        f"嵌入模型实际维度 {embedder.dim} 与预期 {config.embedder_dim} 不一致"
                    )
                vectors = embedder.embed_documents([chunk.text for chunk in all_chunks])
                store.upsert(all_chunks, vectors)
            chunks_added = len(all_chunks)
            chunks_updated = 0
            chunks_removed = 0
            manifest_documents = {
                entry["doc_id"]: _manifest_entry(
                    entry, sum(1 for c in all_chunks if c.doc_id == entry["doc_id"])
                )
                for entry in entries
            }
            report_added = [entry["relpath"] for entry in entries]
            report_updated: list[str] = []
            report_unchanged: list[str] = []
            report_removed: list[str] = []
        else:
            store = _open_backend(config, index_dir, allow_existing=True)
            # 先删：语料中消失的文档、以及内容已变更需要重写的文档
            stale_doc_ids = list(removed) + list(updated)
            for doc_id in stale_doc_ids:
                store.delete(doc_id)
            chunks_removed = sum(
                1 for chunk in kept_chunks if chunk.doc_id in set(stale_doc_ids)
            )

            changed_entries = [
                entry for entry in entries if entry["doc_id"] in set(added) | set(updated)
            ]
            new_chunks: list[Chunk] = []
            for entry in changed_entries:
                new_chunks.extend(_chunk_document(entry, chunker))
            if new_chunks:
                embedder = _make_embedder(config.embedder_kind)
                if int(embedder.dim) != config.embedder_dim:
                    raise IngestError(
                        f"嵌入模型实际维度 {embedder.dim} 与预期 {config.embedder_dim} 不一致"
                    )
                vectors = embedder.embed_documents([chunk.text for chunk in new_chunks])
                store.upsert(new_chunks, vectors)

            # 语料中消失的文档与内容已变更的文档：旧 chunk 一并从真相源里剔除，
            # 否则 chunks.jsonl 会留下已删除文档的 chunk，与向量库条目数对不上
            stale_ids = set(removed) | set(updated)
            kept_chunks = [chunk for chunk in kept_chunks if chunk.doc_id not in stale_ids]
            all_chunks = kept_chunks + new_chunks
            all_chunks.sort(key=_chunk_sort_key)

            chunks_added = sum(1 for chunk in new_chunks if chunk.doc_id in set(added))
            chunks_updated = sum(1 for chunk in new_chunks if chunk.doc_id in set(updated))

            manifest_documents = {}
            for entry in entries:
                count = sum(1 for chunk in all_chunks if chunk.doc_id == entry["doc_id"])
                manifest_documents[entry["doc_id"]] = _manifest_entry(entry, count)
            report_added = [new_documents[d]["relpath"] for d in added]
            report_updated = [new_documents[d]["relpath"] for d in updated]
            report_unchanged = [new_documents[d]["relpath"] for d in unchanged]
            report_removed = [old_documents[d].get("relpath", d) for d in removed]

        vector_count = store.count()
        if vector_count != len(all_chunks):
            raise IngestError(
                f"向量库条目数({vector_count})与 chunk 数({len(all_chunks)})不一致，入库已中止"
            )

        # 计数一致后才允许落盘：失败时磁盘上的旧索引保持自洽，可直接重试
        _persist_backend(store, config, index_dir)

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "corpus_root": str(corpus),
            "documents": manifest_documents,
            "total_chunks": len(all_chunks),
            "anomalies": anomalies,
        }

        created_at = str(existing.meta.get("created_at") or _now_iso()) if existing else _now_iso()
        meta = {
            "schema_version": SCHEMA_VERSION,
            "index_id": index_id,
            "config_hash": config_hash,
            "config": config.to_dict(),
            "corpus_root": str(corpus),
            "profile": options.profile,
            "created_at": created_at,
            "updated_at": _now_iso(),
            "counts": {"documents": len(manifest_documents), "chunks": len(all_chunks)},
        }

        report = IngestReport(
            profile=options.profile,
            index_id=index_id,
            index_dir=str(index_dir),
            config_hash=config_hash,
            corpus_root=str(corpus),
            mode=mode,
            documents_total=len(manifest_documents),
            added=report_added,
            updated=report_updated,
            unchanged=report_unchanged,
            removed=report_removed,
            chunks_total=len(all_chunks),
            chunks_added=chunks_added,
            chunks_updated=chunks_updated,
            chunks_removed=chunks_removed,
            skipped=skipped,
            invalid_paths=invalid_paths,
            symlinked_files=list(anomalies["symlinked_files"]),
            symlinked_dirs=list(anomalies["symlinked_dirs"]),
            alias_groups=[list(group) for group in anomalies["alias_groups"]],
            duplicate_groups=[list(group) for group in anomalies["duplicate_groups"]],
            elapsed_ms=(time.perf_counter() - started) * 1000,
            rebuilt_reason=rebuild_reason,
        )

        # 产物先落在 staging，再整体搬进索引目录：读者要么看到旧版本，要么看到新版本
        _atomic_write_text(staging / CHUNKS_FILE, _dump_chunks(all_chunks))
        _atomic_write_json(staging / MANIFEST_FILE, manifest)
        _atomic_write_json(staging / META_FILE, meta)
        _atomic_write_json(staging / REPORT_FILE, report.to_dict())
        for name in (CHUNKS_FILE, MANIFEST_FILE, META_FILE, REPORT_FILE):
            os.replace(staging / name, index_dir / name)

        _atomic_write_json(
            profile_root / CURRENT_FILE,
            {
                "profile": options.profile,
                "index_id": index_id,
                "dir": str(Path("indexes") / index_id),
                "config_hash": config_hash,
                "updated_at": _now_iso(),
            },
        )

        if options.prune:
            report.pruned_dirs = _prune_old_indexes(
                indexes_dir, keep_id=index_id, keep=options.keep_versions
            )
    except Exception:
        # 全量重建失败时清掉半成品目录，旧索引与 current.json 不受影响
        if mode == "full":
            shutil.rmtree(index_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    report.elapsed_ms = (time.perf_counter() - started) * 1000
    return report


def _prune_old_indexes(indexes_dir: Path, *, keep_id: str, keep: int) -> list[str]:
    """清理旧索引目录，保留最近 keep 个版本（当前版本必留）。

    排序键用 ``(updated_at, generation, name)``：updated_at 只精确到秒，同一秒内
    生成的多个版本必须靠 generation 区分，否则"保留最近 N 个"会随机留错目录。
    """
    if not indexes_dir.is_dir():
        return []
    entries: list[tuple[str, Path, tuple[str, int, str]]] = []
    for child in sorted(indexes_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        existing = _read_index(child)
        updated_at = str(existing.meta.get("updated_at", "")) if existing else ""
        entries.append((child.name, child, (updated_at, _generation_of(child.name), child.name)))

    entries.sort(key=lambda item: item[2], reverse=True)

    kept = {keep_id}
    for name, _path, _key in entries:
        if name == keep_id:
            continue
        if len(kept) >= keep:
            break
        kept.add(name)

    removed: list[str] = []
    for name, path, _key in entries:
        if name in kept:
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(name)
    return removed


# --------------------------------------------------------------------- 打开索引
def _rrf_fuse(
    dense: Sequence[ScoredChunk],
    sparse: Sequence[ScoredChunk],
    rrf_k: int = DEFAULT_RRF_K,
) -> list[ScoredChunk]:
    """Reciprocal Rank Fusion：只用名次，不用原始分值加权。"""
    scores: dict[tuple[str, str], float] = {}
    chunks: dict[tuple[str, str], Chunk] = {}
    dense_rank: dict[tuple[str, str], int] = {}
    sparse_rank: dict[tuple[str, str], int] = {}

    for rank, item in enumerate(dense, 1):
        key = (item.chunk.doc_id, item.chunk.chunk_id)
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        chunks[key] = item.chunk
        dense_rank[key] = rank
    for rank, item in enumerate(sparse, 1):
        key = (item.chunk.doc_id, item.chunk.chunk_id)
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        chunks[key] = item.chunk
        sparse_rank[key] = rank

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    return [
        ScoredChunk(
            chunk=chunks[key],
            score=score,
            dense_rank=dense_rank.get(key),
            sparse_rank=sparse_rank.get(key),
        )
        for key, score in ordered
    ]


class IndexBundle:
    """打开后的索引：chunk 集合 + 向量后端 + 重建好的 BM25。"""

    def __init__(
        self,
        index_dir: Path,
        meta: dict[str, Any],
        manifest: dict[str, Any],
        chunks: list[Chunk],
        vector_store: Any,
        bm25: BM25Index,
    ) -> None:
        self.index_dir = index_dir
        self.meta = meta
        self.manifest = manifest
        self.chunks = chunks
        self.vector_store = vector_store
        self.bm25 = bm25
        self.config = IndexConfig.from_dict(meta.get("config") or {})
        self._embedder: Any = None

    # ------------------------------------------------------------------ 只读属性
    @property
    def index_id(self) -> str:
        return str(self.meta.get("index_id", ""))

    @property
    def documents(self) -> dict[str, Any]:
        return dict(self.manifest.get("documents", {}) or {})

    @property
    def anomalies(self) -> dict[str, Any]:
        """语料异常（软链 / 别名 / 重复内容），由入库时扫描得出并落进 manifest。"""
        return dict(self.manifest.get("anomalies", {}) or {})

    def count(self) -> int:
        return len(self.chunks)

    def doc_ids_for_relpath(self, relpath: str) -> list[str]:
        """相对路径 -> 全部 doc_id。评测金标靠它把 (relpath, index) 解析成 chunk_id。"""
        return [
            doc_id
            for doc_id, doc in self.documents.items()
            if doc.get("relpath") == relpath
        ]

    def doc_id_for_relpath(self, relpath: str) -> str | None:
        """相对路径 -> 唯一 doc_id。

        命中多条时**显式报错**而不是返回第一条：relpath 是金标反查 chunk 的
        唯一坐标，返回第一条等于把金标静默解析到别的文档上 —— 那会让评测
        数字错得没有征兆。索引侧已在入库时挡住重复 relpath，这里是读侧的兜底。
        """
        doc_ids = self.doc_ids_for_relpath(relpath)
        if not doc_ids:
            return None
        if len(doc_ids) > 1:
            raise IngestError(
                f"relpath {relpath!r} 对应多个 doc_id: {', '.join(sorted(doc_ids))}；"
                "索引存在歧义，请重新入库"
            )
        return doc_ids[0]

    def chunks_by_relpath(self, relpath: str) -> list[Chunk]:
        doc_id = self.doc_id_for_relpath(relpath)
        if doc_id is None:
            return []
        return [chunk for chunk in self.chunks if chunk.doc_id == doc_id]

    def get_chunk(self, doc_id: str, chunk_id: str) -> Chunk | None:
        for chunk in self.chunks:
            if chunk.doc_id == doc_id and chunk.chunk_id == chunk_id:
                return chunk
        return None

    # ------------------------------------------------------------------ 检索
    def _embed_query(self, query: str):
        if self._embedder is None:
            self._embedder = _make_embedder(self.config.embedder_kind)
        vector = self._embedder.embed_query(query)
        if int(vector.shape[0]) != self.config.embedder_dim:
            raise IngestError(
                f"查询向量维度 {vector.shape[0]} 与索引维度 {self.config.embedder_dim} 不一致"
            )
        return vector

    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        mode: str = "hybrid",
        candidate_k: int = DEFAULT_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """统一检索入口：dense / sparse / hybrid(RRF)。

        评测脚本与线上工具都走这个入口，避免"评测行为 ≠ 线上行为"。
        """
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        if mode == "dense":
            hits = self.vector_store.query(self._embed_query(query), top_k, filters)
            return [replace(hit, dense_rank=rank) for rank, hit in enumerate(hits, 1)]
        if mode == "sparse":
            hits = self.bm25.search(query, top_k, filters)
            return [replace(hit, sparse_rank=rank) for rank, hit in enumerate(hits, 1)]
        if mode == "hybrid":
            dense = self.vector_store.query(self._embed_query(query), candidate_k, filters)
            sparse = self.bm25.search(query, candidate_k, filters)
            return _rrf_fuse(dense, sparse, rrf_k)[:top_k]
        raise ValueError(f"未知的检索模式: {mode}（可选: dense / sparse / hybrid）")


def open_index(
    index_dir: str | Path | None = None,
    *,
    profile: str = DEFAULT_PROFILE,
    index_root: str | Path | None = None,
) -> IndexBundle:
    """打开一个已落盘的索引。

    Args:
        index_dir: 索引目录；为 None 时按 ``index_root/<profile>/current.json`` 定位。
        profile: profile 名（index_dir 为 None 时生效）。
        index_root: 索引根目录，默认 ``db/rag``。

    Raises:
        IngestError: 索引不存在、文件损坏、向量数与 chunk 数不一致。
    """
    if index_dir is None:
        root = Path(index_root or DEFAULT_INDEX_ROOT).expanduser().resolve() / profile
        current_path = root / CURRENT_FILE
        if not current_path.is_file():
            raise IngestError(f"没有可用的索引指针: {current_path}（先执行 scripts/ingest.py）")
        current = _read_json(current_path)
        target = root / str(current.get("dir") or "")
    else:
        target = Path(index_dir).expanduser().resolve()

    if not target.is_dir():
        raise IngestError(f"索引目录不存在: {target}")

    meta_path = target / META_FILE
    if not meta_path.is_file():
        raise IngestError(f"索引缺少 {META_FILE}: {target}")
    meta = _read_json(meta_path)

    manifest_path = target / MANIFEST_FILE
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {"documents": {}}

    chunks = _load_chunks(target / CHUNKS_FILE)
    config = IndexConfig.from_dict(meta.get("config") or {})

    store = _open_backend(config, target, allow_existing=True)
    vector_count = store.count()
    if vector_count != len(chunks):
        raise IngestError(
            f"索引向量数({vector_count})与 chunk 数({len(chunks)})不一致，索引不可用，请重新入库"
        )

    # BM25 不落盘，由唯一真相源 chunks.jsonl 重建
    bm25 = BM25Index()
    bm25.add(chunks)

    return IndexBundle(target, meta, manifest, chunks, store, bm25)


__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_INDEX_ROOT",
    "DEFAULT_PROFILE",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_RRF_K",
    "IndexConfig",
    "IngestOptions",
    "IngestReport",
    "IndexBundle",
    "build_index",
    "open_index",
]
__version__ = "0.0.1"
__author__ = "tmt"
__license__ = "MIT"
__title__ = "pipeline"
