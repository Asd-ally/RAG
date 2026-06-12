"""知识库管理 — 文档列表 / 删除 / 清空"""

import sqlite3
from pathlib import Path

from config import CHROMA_PERSIST_DIR, COLLECTION_FAQ, COLLECTION_DOCUMENTS, SEARCH_COLLECTIONS


def _sqlite_path() -> Path:
    return Path(CHROMA_PERSIST_DIR) / "chroma.sqlite3"


def _get_collection(collection_name: str):
    """直接打开 Chroma collection，不初始化 embedding 客户端。"""
    import chromadb
    from pathlib import Path

    if not Path(CHROMA_PERSIST_DIR).exists():
        return None
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        return client.get_collection(collection_name)
    except Exception:
        return None


def _load_vs(collection_name: str = COLLECTION_DOCUMENTS):
    from pathlib import Path
    if not Path(CHROMA_PERSIST_DIR).exists():
        return None
    from langchain_chroma import Chroma
    from utils.embeddings_client import get_embeddings

    embeddings = get_embeddings()
    return Chroma(persist_directory=CHROMA_PERSIST_DIR, embedding_function=embeddings,
                  collection_name=collection_name)


def _load_all_collections() -> list:
    """加载所有检索用的 collection"""
    vss = []
    for name in SEARCH_COLLECTIONS:
        vs = _load_vs(name)
        if vs is not None and vs._collection.count() > 0:
            vss.append(vs)
    return vss


def get_kb_stats() -> dict:
    """获取知识库统计：遍历所有 collection 汇总"""
    db_path = _sqlite_path()
    if not db_path.exists():
        return {"total_chunks": 0, "files": [], "faq_count": 0}

    with sqlite3.connect(db_path) as conn:
        file_rows = conn.execute("""
            SELECT src.string_value, COUNT(*) AS chunks
            FROM embedding_metadata src
            LEFT JOIN embedding_metadata typ
                ON typ.id = src.id AND typ.key = 'type'
            WHERE src.key = 'source'
              AND COALESCE(typ.string_value, '') != '.faq'
            GROUP BY src.string_value
            ORDER BY src.string_value
        """).fetchall()
        faq_chunks = conn.execute("""
            SELECT COUNT(*)
            FROM embedding_metadata
            WHERE key = 'type' AND string_value = '.faq'
        """).fetchone()[0]

    files_list = []
    for src, count in file_rows:
        fmt = src.rsplit(".", 1)[-1] if "." in src else "?"
        files_list.append({
            "name": src,
            "chunks": count,
            "format": fmt,
            "collection": COLLECTION_DOCUMENTS,
        })

    return {
        "total_chunks": sum(row[1] for row in file_rows) + faq_chunks,
        "files": files_list,
        "faq_count": faq_chunks,
    }


def delete_document(source_name: str) -> int:
    """按文件名删除文档（在 documents collection 中），返回删除的块数"""
    col = _get_collection(COLLECTION_DOCUMENTS)
    if col is None:
        return 0
    before = col.count()
    col.delete(where={"source": source_name})
    return before - col.count()


def clear_knowledge_base() -> int:
    """清空所有 collection 的知识库，返回删除的块数"""
    import chromadb
    from pathlib import Path

    path = Path(CHROMA_PERSIST_DIR)
    if not path.exists():
        return 0

    # 先统计
    total = 0
    for name in SEARCH_COLLECTIONS:
        col = _get_collection(name)
        if col:
            total += col.count()

    # 通过 ChromaDB API 删除 collection（正确释放文件锁）
    try:
        client = chromadb.PersistentClient(path=str(path))
        for name in SEARCH_COLLECTIONS:
            try:
                client.delete_collection(name)
            except Exception:
                pass
    except Exception:
        # 如果 chroma_db 已损坏，直接删除目录
        import shutil
        shutil.rmtree(str(path), ignore_errors=True)

    return total


def get_document_preview(source_name: str, max_chars: int = 500) -> str | None:
    """获取文档内容预览"""
    col = _get_collection(COLLECTION_DOCUMENTS)
    if col is None:
        return None
    data = col.get(where={"source": source_name}, limit=100, include=["documents"])
    if not data["documents"]:
        return None
    preview = ""
    for text in data["documents"]:
        preview += text
        if len(preview) >= max_chars:
            break
    return preview[:max_chars]


def add_faq_entry(question: str, answer: str) -> str:
    """添加 FAQ 问答对到 FAQ 专属 collection，返回 faq_id

    Q+A 合并为单一 chunk，避免重排序/词法裁剪阶段丢失答案。
    """
    import uuid
    from core.vector_store import create_vectorstore_from_texts

    faq_id = uuid.uuid4().hex[:12]
    metadata = {"source": question, "faq_id": faq_id, "question": question, "type": ".faq"}
    create_vectorstore_from_texts(
        [f"问：{question}\n答：{answer}"],
        [metadata],
        collection_name=COLLECTION_FAQ,
    )
    return faq_id


def list_faq_entries() -> list[dict]:
    """列出所有 FAQ 条目（按 faq_id 去重）"""
    db_path = _sqlite_path()
    if not db_path.exists():
        return []

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("""
            SELECT fid.string_value, MIN(q.string_value)
            FROM embedding_metadata fid
            JOIN embedding_metadata typ
                ON typ.id = fid.id AND typ.key = 'type' AND typ.string_value = '.faq'
            LEFT JOIN embedding_metadata q
                ON q.id = fid.id AND q.key = 'question'
            WHERE fid.key = 'faq_id'
            GROUP BY fid.string_value
            ORDER BY MIN(q.string_value)
        """).fetchall()
    return [{"faq_id": fid, "question": question or "?"} for fid, question in rows]


def delete_faq_entry(faq_id: str) -> int:
    """按 faq_id 删除 FAQ 问答对，返回删除的块数"""
    col = _get_collection(COLLECTION_FAQ)
    if col is None:
        return 0
    before = col.count()
    col.delete(where={"faq_id": faq_id})
    return before - col.count()


def get_available_sources() -> list[str]:
    """返回所有可检索的文档源名称（排除 FAQ）"""
    db_path = _sqlite_path()
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("""
            SELECT DISTINCT src.string_value
            FROM embedding_metadata src
            LEFT JOIN embedding_metadata typ
                ON typ.id = src.id AND typ.key = 'type'
            WHERE src.key = 'source'
              AND COALESCE(typ.string_value, '') != '.faq'
            ORDER BY src.string_value
        """).fetchall()
    return [row[0] for row in rows]
