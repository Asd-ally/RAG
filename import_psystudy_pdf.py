"""Import parsed PDF chunks from the psystudy project into this RAG knowledge base."""

from __future__ import annotations

import argparse
from pathlib import Path

from config import COLLECTION_DOCUMENTS
from core.kb_manager import delete_document
from core.rag_runtime import clear_runtime_cache
from core.vector_store import create_vectorstore_from_texts
from utils.text_processor import clean_ocr_text


PSYSTUDY_CHROMA_DIR = Path("G:/\u5fc3\u7406\u5b66/psystudy/backend/app/data/chroma_db")
DEFAULT_SOURCE_NAME = (
    "\u666e\u901a\u5fc3\u7406\u5b66\uff08\u7b2c\u516d\u7248\uff09 "
    "(\u5f6d\u8043\u9f84\uff0c\u9648\u5b9d\u56fd) "
    "(z-library.sk, 1lib.sk, z-lib.sk).pdf"
)


def _load_source_chunks(source_chroma_dir: Path, collection_name: str) -> tuple[list[str], list[dict]]:
    import chromadb

    client = chromadb.PersistentClient(path=str(source_chroma_dir))
    collection = client.get_collection(collection_name)
    total = collection.count()
    data = collection.get(limit=total, include=["documents", "metadatas"])

    rows = []
    for text, metadata in zip(data.get("documents") or [], data.get("metadatas") or []):
        if not text or not text.strip():
            continue
        meta = dict(metadata or {})
        rows.append((text.strip(), meta))

    rows.sort(key=lambda item: (
        int(item[1].get("page_start") or 0),
        int(item[1].get("chunk_index") or 0),
    ))
    return [row[0] for row in rows], [row[1] for row in rows]


def import_chunks(
    source_chroma_dir: Path,
    source_collection: str,
    source_name: str,
    replace: bool,
    dry_run: bool,
) -> dict:
    raw_texts, raw_metadatas = _load_source_chunks(source_chroma_dir, source_collection)
    texts = []
    source_metadatas = []
    for text, meta in zip(raw_texts, raw_metadatas):
        cleaned = clean_ocr_text(text)
        if len(cleaned) < 30:
            continue
        texts.append(cleaned)
        source_metadatas.append(meta)
    metadatas = []
    for index, meta in enumerate(source_metadatas):
        metadatas.append({
            "source": source_name,
            "type": ".pdf",
            "origin": "psystudy",
            "origin_collection": source_collection,
            "origin_book_id": meta.get("book_id"),
            "origin_book_title": meta.get("book_title"),
            "chapter_title": meta.get("chapter_title") or "",
            "chunk_index": int(meta.get("chunk_index") or index),
            "page_start": int(meta.get("page_start") or 0),
            "page_end": int(meta.get("page_end") or meta.get("page_start") or 0),
        })

    if dry_run:
        return {"loaded": len(texts), "deleted": 0, "imported": 0}

    deleted = delete_document(source_name) if replace else 0
    if texts:
        create_vectorstore_from_texts(
            texts,
            metadatas,
            collection_name=COLLECTION_DOCUMENTS,
        )
    clear_runtime_cache()
    return {"loaded": len(texts), "deleted": deleted, "imported": len(texts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-chroma-dir", type=Path, default=PSYSTUDY_CHROMA_DIR)
    parser.add_argument("--source-collection", default="book_3")
    parser.add_argument("--source-name", default=DEFAULT_SOURCE_NAME)
    parser.add_argument("--append", action="store_true", help="Do not delete existing chunks for source-name first.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = import_chunks(
        source_chroma_dir=args.source_chroma_dir,
        source_collection=args.source_collection,
        source_name=args.source_name,
        replace=not args.append,
        dry_run=args.dry_run,
    )
    print(result)


if __name__ == "__main__":
    main()
