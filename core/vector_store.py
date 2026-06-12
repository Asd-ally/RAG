"""ChromaDB 向量数据库管理"""

from __future__ import annotations

from langchain_core.documents import Document

from config import CHROMA_PERSIST_DIR, COLLECTION_DOCUMENTS


def create_vectorstore(
    documents: list[Document],
    persist_dir: str = CHROMA_PERSIST_DIR,
    collection_name: str = COLLECTION_DOCUMENTS,
) -> Chroma:
    """从 Document 列表创建向量数据库"""
    from langchain_chroma import Chroma
    from utils.embeddings_client import get_embeddings

    embeddings = get_embeddings()
    return Chroma.from_documents(
        documents, embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )


def create_vectorstore_from_texts(
    texts: list[str],
    metadatas: list[dict] | None = None,
    persist_dir: str = CHROMA_PERSIST_DIR,
    collection_name: str = COLLECTION_DOCUMENTS,
) -> Chroma:
    """从文本列表创建向量数据库"""
    from langchain_chroma import Chroma
    from utils.embeddings_client import get_embeddings

    embeddings = get_embeddings()
    return Chroma.from_texts(
        texts, embeddings,
        metadatas=metadatas,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )


def load_vectorstore(persist_dir: str = CHROMA_PERSIST_DIR,
                     collection_name: str = COLLECTION_DOCUMENTS) -> Chroma | None:
    """加载已有向量数据库，不存在则返回 None"""
    from pathlib import Path
    from langchain_chroma import Chroma
    from utils.embeddings_client import get_embeddings

    if not Path(persist_dir).exists():
        return None
    embeddings = get_embeddings()
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings,
                  collection_name=collection_name)


def get_collection_stats(vectorstore: Chroma) -> dict:
    """获取向量库统计信息"""
    count = vectorstore._collection.count()
    return {"total_chunks": count}
