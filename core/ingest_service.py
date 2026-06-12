"""Document ingest service used by the FastAPI app and scripts."""

from __future__ import annotations

import uuid
from pathlib import Path

from collections.abc import Callable
from typing import Any

from config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_DOCUMENTS


def _temporary_upload_path(filename: str, upload_dir: Path | str = "data") -> Path:
    original_name = Path(filename).name
    return Path(upload_dir) / f".upload_{uuid.uuid4().hex}_{original_name}"


def ingest_uploaded_files(
    files_payload: list[tuple[str, bytes]],
    progress_callback: Callable[[str, int, str, int], Any] | None = None,
) -> dict:
    """Parse, chunk and import uploaded files while preserving original names."""
    from core.vector_store import create_vectorstore_from_texts
    from utils.document_parser import parse_document
    from utils.text_processor import clean_text, chunk_text

    total = 0
    imported = []
    skipped = []
    for filename, content in files_payload:
        original_name = Path(filename).name
        if progress_callback:
            progress_callback("saving", 5, "正在保存上传文件", 0)
        tmp_path = _temporary_upload_path(original_name)
        tmp_path.parent.mkdir(exist_ok=True)
        tmp_path.write_bytes(content)
        try:
            if progress_callback:
                progress_callback("parsing", 15, "正在解析文档文本", 0)
            text, status = parse_document(str(tmp_path))
            if not text:
                skipped.append({"name": original_name, "reason": status})
                continue
            if progress_callback:
                progress_callback("chunking", 45, "正在清洗文本并切分", 0)
            cleaned = clean_text(text)
            doc_type = Path(original_name).suffix
            chunks = chunk_text(cleaned, doc_type=doc_type)
            if not chunks:
                skipped.append({"name": original_name, "reason": "无可提取文本"})
                continue
            if progress_callback:
                progress_callback(
                    "embedding",
                    70,
                    f"已切分 {len(chunks)} 个文本块，正在写入向量库",
                    len(chunks),
                )
            metadatas = [
                {
                    "source": original_name,
                    "type": doc_type,
                    "chunk_size": CHUNK_SIZE,
                    "chunk_overlap": CHUNK_OVERLAP,
                }
                for _ in chunks
            ]
            create_vectorstore_from_texts(chunks, metadatas, collection_name=COLLECTION_DOCUMENTS)
            if progress_callback:
                progress_callback("done", 100, f"解析完成，导入 {len(chunks)} 个文本块", len(chunks))
            total += len(chunks)
            imported.append({"name": original_name, "chunks": len(chunks)})
        finally:
            tmp_path.unlink(missing_ok=True)
    return {"total": total, "imported": imported, "skipped": skipped}
