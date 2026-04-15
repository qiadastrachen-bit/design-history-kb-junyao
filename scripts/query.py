"""
query.py
基于 ChromaDB 向量库的 RAG 知识检索
先从本地知识库检索相关文档片段，再交给 DeepSeek 生成回答
"""

import os
import sys
from typing import List
from pydantic import PrivateAttr

import requests as http_requests

try:
    import chromadb
    from llama_index.core import VectorStoreIndex, StorageContext, QueryBundle
    from llama_index.core.embeddings import BaseEmbedding
    from llama_index.llms.ollama import Ollama
    from llama_index.vector_stores.chroma import ChromaVectorStore
except ImportError as e:
    print(f"[错误] 缺少依赖库: {e}")
    print("请执行: pip install requests llama-index llama-index-llms-ollama chromadb")
    sys.exit(1)


class OllamaRequestsEmbedding(BaseEmbedding):
    """使用 requests 直接调用 Ollama embed API（绕过 ollama 库的兼容性问题）"""

    model_name: str = "nomic-embed-text"
    _base_url: str = PrivateAttr(default="http://localhost:11434")

    def __init__(self, model_name: str = "nomic-embed-text", base_url: str = "http://localhost:11434", **kwargs):
        super().__init__(model_name=model_name, **kwargs)
        self._base_url = base_url

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._call_embed_api([query])[0]

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._call_embed_api([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._call_embed_api(texts)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)

    def _call_embed_api(self, input_texts: List[str]) -> List[List[float]]:
        """调用 Ollama /api/embed 端点"""
        resp = http_requests.post(
            f"{self._base_url}/api/embed",
            json={"model": self.model_name, "input": input_texts},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("embeddings", [])


# ===== 配置 =====
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "deepseek-r1:7b"
EMBED_MODEL = "nomic-embed-text"
TOP_K = 3  # 检索最相关的 K 个文档片段


def load_index(chroma_dir: str) -> VectorStoreIndex:
    """从已有的 ChromaDB 加载向量索引"""
    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    chroma_collection = chroma_client.get_collection("design_history_docs")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    embed_model = OllamaRequestsEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    llm = Ollama(model=MODEL_NAME, base_url=OLLAMA_BASE_URL, request_timeout=300)

    index = VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context,
        embed_model=embed_model,
    )

    # 设置查询引擎的 LLM
    query_engine = index.as_query_engine(
        llm=llm,
        similarity_top_k=TOP_K,
        response_mode="refine",  # 使用 refine 模式获得更精确的回答
    )

    return query_engine


def interactive_query(query_engine):
    """交互式问答循环"""
    print("=" * 50)
    print("  RAG 知识检索 - 国宝文物问答系统")
    print("  输入 'quit' 退出")
    print("=" * 50)

    while True:
        try:
            question = input("\n请输入问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not question:
            continue
        if question.lower() == "quit":
            print("再见！")
            break

        print(f"\n正在检索知识库并生成回答...")
        try:
            response = query_engine.query(question)
            print(f"\n回答:\n{response}")
        except Exception as e:
            print(f"[错误] 查询失败: {e}")


def main():
    chroma_dir = os.path.abspath(CHROMA_DIR)

    # 检查向量库是否存在
    if not os.path.exists(chroma_dir):
        print(f"[错误] 向量库不存在: {chroma_dir}")
        print("请先运行: python scripts/batch_import_docs.py 构建知识库")
        sys.exit(1)

    print(f"[INFO] 从 {chroma_dir} 加载向量索引...")
    try:
        query_engine = load_index(chroma_dir)
    except Exception as e:
        print(f"[错误] 加载向量索引失败: {e}")
        print("可能需要重新运行 batch_import_docs.py")
        sys.exit(1)

    print("[OK] 向量索引加载成功")
    interactive_query(query_engine)


if __name__ == "__main__":
    main()
