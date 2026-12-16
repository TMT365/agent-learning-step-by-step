from dotenv import load_dotenv
load_dotenv()
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from openai import OpenAI


# ========== 1. 文档切分（简易递归版） ==========
def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """按段落→句子→字符的优先级递归切分，尽量保持语义完整。"""
    separators = ["\n\n", "\n", "。", "！", "？", ".", "!", "?", " "]
    chunks = []

    def _split(segment: str):
        if len(segment) <= chunk_size:
            if segment.strip():
                chunks.append(segment.strip())
            return
        # 尝试用分隔符切
        for sep in separators:
            if sep in segment:
                parts = segment.split(sep)
                current = ""
                for part in parts:
                    candidate = current + part + sep if current else part + sep
                    if len(candidate) > chunk_size and current:
                        chunks.append(current.strip())
                        current = part + sep
                    else:
                        current = candidate
                if current.strip():
                    chunks.append(current.strip())
                return
        # 无分隔符可用，强制按字符切
        for i in range(0, len(segment), chunk_size - overlap):
            piece = segment[i:i + chunk_size]
            if piece.strip():
                chunks.append(piece.strip())

    _split(text)
    # 去重并过滤过短片段
    seen = set()
    result = []
    for c in chunks:
        if c not in seen and len(c) >= 20:
            seen.add(c)
            result.append(c)
    return result


# ========== 2. 向量化 ==========
# 用本地模型，中文推荐 BAAI/bge-small-zh-v1.5，英文可用 all-MiniLM-L6-v2
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")


def embed(texts: list[str]) -> np.ndarray:
    """返回归一化后的向量矩阵，用于余弦相似度检索。"""
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=32)
    return np.asarray(vecs, dtype="float32")


# ========== 3. 向量存储与检索 ==========
class VectorStore:
    def __init__(self, dim: int):
        # IndexFlatIP + 归一化向量 = 余弦相似度
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[str] = []

    def add(self, chunks: list[str]):
        vecs = embed(chunks)
        self.index.add(vecs)
        self.chunks.extend(chunks)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        q_vec = embed([query])
        scores, ids = self.index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx >= 0:
                results.append((self.chunks[idx], float(score)))
        return results


BASE_URL = os.environ.get("BASE_URL")
API_KEY = os.environ.get("API_KEY")
MODEL_ID = os.environ.get("MODEL_ID")

client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
        timeout=60,
    )

# ========== 4. 生成（OpenAI 兼容接口） ==========
def generate_answer(context: str, question: str) -> str:
    prompt = f"""仅根据以下上下文回答问题。如果上下文不包含答案，请直接说“我不知道”。

上下文：
{context}

问题：{question}
"""
    resp = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0,
    )

    return resp.choices[0].message.content


# ========== 5. 组装 RAG 流程 ==========
def build_rag(document_text: str):
    chunks = split_text(document_text, chunk_size=500, overlap=50)
    print(f"切分得到 {len(chunks)} 个片段")

    dim = model.get_embedding_dimension()
    store = VectorStore(dim)
    store.add(chunks)
    return store


def ask(store: VectorStore, question: str, top_k: int = 3) -> str:
    results = store.search(question, top_k=top_k)
    context = "\n\n---\n\n".join([chunk for chunk, _ in results])
    return generate_answer(context, question)


# ========== 使用示例 ==========
if __name__ == "__main__":
    # 示例文档（实际使用时从文件读取）
    doc = """
    RAG（检索增强生成）是一种将信息检索与大语言模型结合的技术。
    它先从知识库中检索与问题相关的片段，再把片段作为上下文交给大模型生成答案。
    RAG 的核心优势在于：让模型的回答有据可依，减少幻觉。
    FAISS 是 Meta 开源的向量相似度检索库，支持 CPU 和 GPU，适合本地部署。
    向量检索的关键是先把文本转成向量，再通过余弦相似度或内积找到最相近的片段。
    """

    store = build_rag(doc)
    answer = ask(store, "RAG 的核心优势是什么？")
    print(answer)