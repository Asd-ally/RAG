"""Runtime cache for RAG retrieval components.

Keeping retriever construction here lets FastAPI reuse expensive BM25 and
vectorstore setup across requests.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document

from config import CHROMA_PERSIST_DIR, FETCH_K


def get_kb_token() -> tuple[int, int]:
    """Return a cheap cache token for the persisted Chroma database."""
    db_path = Path(CHROMA_PERSIST_DIR) / "chroma.sqlite3"
    if not db_path.exists():
        return (0, 0)
    stat = db_path.stat()
    return (stat.st_mtime_ns, stat.st_size)


def _source_filter_from_tuple(sources: tuple[str, ...]) -> dict | None:
    if not sources:
        return None
    return {"source": {"$in": list(sources)}}


def _build_chunks(vss: list, where: dict | None = None) -> list[Document]:
    chunks = []
    for vs in vss:
        total = vs._collection.count()
        if total == 0:
            continue
        kwargs = {"limit": total}
        if where:
            kwargs["where"] = where
        data = vs.get(**kwargs)
        for text, meta in zip(data["documents"], data["metadatas"]):
            chunks.append(Document(page_content=text, metadata=meta))
    return chunks


@lru_cache(maxsize=16)
def get_retriever_components(
    kb_token: tuple[int, int],
    mode: str,
    sources: tuple[str, ...],
    top_k: int,
):
    """Build and cache vectorstores, chunks and retriever for a query config."""
    from core.kb_manager import _load_all_collections
    from core.retriever import create_retriever

    vss = _load_all_collections()
    where_filter = _source_filter_from_tuple(sources)
    chunks = _build_chunks(vss, where=where_filter)
    retriever = create_retriever(
        vss,
        chunks,
        mode=mode,
        top_k=top_k,
        fetch_k=FETCH_K,
        where_filter=where_filter,
    )
    return vss, retriever, where_filter


def clear_runtime_cache() -> None:
    get_retriever_components.cache_clear()
