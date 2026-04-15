"""
batch_import_docs.py
批量导入文档到 ChromaDB 向量库，用于 RAG 知识库检索
支持 .md / .txt / .docx 格式
"""

import os
import glob
import hashlib
import requests as http_requests
from pathlib import Path
from typing import List
from pydantic import PrivateAttr

try:
    import chromadb
    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.embeddings import BaseEmbedding
    from llama_index.llms.ollama import Ollama
    from llama_index.vector_stores.chroma import ChromaVectorStore
except ImportError as e:
    print(f"[错误] 缺少依赖库: {e}")
    print("请执行: pip install requests llama-index llama-index-llms-ollama chromadb docx2txt pypdf")
    exit(1)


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
DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "deepseek-r1:7b"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

SUPPORTED_EXTENSIONS = [".md", ".txt", ".docx", ".pdf"]


def check_ollama_service() -> bool:
    """检查 Ollama 服务是否可用"""
    import requests
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            print(f"[OK] Ollama 服务可用，已安装模型: {models}")
            return True
    except Exception:
        pass
    print(f"[错误] 无法连接 Ollama 服务 ({OLLAMA_BASE_URL})，请确认容器已启动")
    return False


def pull_embedding_model() -> bool:
    """拉取嵌入模型（如果未安装）"""
    import requests
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        models = [m["name"] for m in resp.json().get("models", [])]
        if any(EMBED_MODEL in m for m in models):
            print(f"[OK] 嵌入模型 {EMBED_MODEL} 已存在")
            return True
    except Exception:
        pass

    print(f"[INFO] 正在拉取嵌入模型 {EMBED_MODEL}（约 274MB，首次需要下载）...")
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/pull",
            json={"name": EMBED_MODEL, "stream": False},
            timeout=600,
        )
        if resp.status_code == 200:
            print(f"[OK] {EMBED_MODEL} 下载完成")
            return True
    except Exception as e:
        print(f"[错误] 下载嵌入模型失败: {e}")
    return False


def scan_documents(docs_dir: str) -> list:
    """扫描文档目录，返回支持的文件列表"""
    files = []
    for ext in SUPPORTED_EXTENSIONS:
        files.extend(glob.glob(os.path.join(docs_dir, "**", f"*{ext}"), recursive=True))
    return sorted(files)


def build_index(docs_dir: str, chroma_dir: str) -> VectorStoreIndex:
    """构建向量索引"""
    print(f"\n[INFO] 加载文档目录: {docs_dir}")

    # 设置 LLM 和 Embedding
    llm = Ollama(model=MODEL_NAME, base_url=OLLAMA_BASE_URL, request_timeout=300)
    embed_model = OllamaRequestsEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 初始化 ChromaDB
    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    chroma_collection = chroma_client.get_or_create_collection("design_history_docs")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 分块配置
    node_parser = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    # 加载文档
    try:
        documents = SimpleDirectoryReader(
            input_dir=docs_dir,
            required_exts=SUPPORTED_EXTENSIONS,
            recursive=True,
        ).load_data()
    except Exception as e:
        print(f"[错误] 加载文档失败: {e}")
        print("请确认 docs 目录下有 .md / .txt / .docx / .pdf 格式的文件")
        return None

    if not documents:
        print("[警告] 文档目录为空，未找到任何文档")
        return None

    print(f"[OK] 成功加载 {len(documents)} 个文档")

    # 构建索引
    print("[INFO] 正在构建向量索引（首次运行可能需要几分钟）...")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[node_parser],
        show_progress=True,
    )

    print(f"[OK] 向量索引构建完成！数据存储在: {chroma_dir}")
    return index


def main():
    print("=" * 50)
    print("  文档批量导入 - 国宝文物知识库构建")
    print("=" * 50)

    # 1. 检查 Ollama 服务
    if not check_ollama_service():
        return

    # 2. 检查嵌入模型
    if not pull_embedding_model():
        print("[错误] 嵌入模型不可用，无法继续")
        return

    # 3. 扫描文档
    docs_dir = os.path.abspath(DOCS_DIR)
    files = scan_documents(docs_dir)
    print(f"\n[INFO] 发现 {len(files)} 个文档文件:")
    for f in files:
        size = os.path.getsize(f)
        # 处理 Windows GBK 编码问题：替换无法编码的字符
        name = os.path.basename(f)
        safe_name = name.encode("gbk", errors="replace").decode("gbk")
        print(f"  - {safe_name} ({size:,} bytes)")

    if not files:
        print("[警告] 未找到任何文档。请将 .md/.txt/.docx/.pdf 文件放入 docs 目录")
        return

    # 4. 构建索引
    chroma_dir = os.path.abspath(CHROMA_DIR)
    index = build_index(docs_dir, chroma_dir)

    if index:
        print("\n" + "=" * 50)
        print("  知识库构建成功！")
        print(f"  文档数: {len(files)}")
        print(f"  向量库: {chroma_dir}")
        print("  现在可以使用 query.py 进行知识检索了")
        print("=" * 50)


if __name__ == "__main__":
    main()
