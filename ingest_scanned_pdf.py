"""Ingest scanned PDF files with a vision model.

This script is for image-only PDFs where PyMuPDF text extraction produces little
or no usable text. It can use the existing API backend or an OpenAI-compatible
vLLM endpoint for vision OCR, then stores the OCR text in the documents
collection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OCR a scanned PDF and ingest it into Chroma.")
    parser.add_argument("pdf", help="PDF file path")
    parser.add_argument("--backend", choices=["vllm", "api"], default="vllm")
    parser.add_argument("--base-url", default=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--api-key", default=os.getenv("VLLM_API_KEY", "vllm"))
    parser.add_argument("--model", default=os.getenv("VLLM_VISION_MODEL", ""))
    parser.add_argument("--mode", choices=["ocr", "describe"], default=os.getenv("VISION_MODE", "ocr"))
    parser.add_argument("--dpi", type=int, default=int(os.getenv("VISION_DPI", "120")))
    parser.add_argument("--concurrency", type=int, default=int(os.getenv("VISION_PAGE_CONCURRENCY", "2")))
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--end-page", type=int, default=0, help="Inclusive. 0 means last page.")
    parser.add_argument("--replace", action="store_true", help="Delete existing chunks for this PDF before ingest.")
    parser.add_argument("--force-ocr", action="store_true", help="Ignore cached OCR page results.")
    parser.add_argument("--no-ingest", action="store_true", help="Only OCR and cache text; do not write Chroma.")
    return parser.parse_args()


def _configure_backend(args: argparse.Namespace) -> None:
    os.environ["BACKEND"] = args.backend
    os.environ["VISION_ENABLED"] = "true"
    os.environ["VISION_MODE"] = args.mode
    os.environ["VISION_DPI"] = str(args.dpi)
    os.environ["VISION_PAGE_CONCURRENCY"] = str(args.concurrency)

    if args.backend == "vllm":
        os.environ["VLLM_BASE_URL"] = args.base_url
        os.environ["VLLM_API_KEY"] = args.api_key
        if args.model:
            os.environ["VLLM_VISION_MODEL"] = args.model


def _check_vllm(base_url: str, api_key: str, model: str) -> None:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"vLLM endpoint is not reachable: {url} ({exc})") from exc

    models = [item.get("id", "") for item in payload.get("data", [])]
    if model and model not in models:
        raise RuntimeError(f"vLLM model '{model}' not found. Available models: {models}")
    if not model and not models:
        raise RuntimeError("vLLM endpoint returned no available models.")


def _cache_path(pdf_path: Path, backend: str, model: str, mode: str, dpi: int) -> Path:
    safe_stem = "".join(ch if ch.isalnum() else "_" for ch in pdf_path.stem)[:120]
    model_tag = "".join(ch if ch.isalnum() else "_" for ch in (model or "default"))[:80]
    return Path("cache") / f"vision_ocr_{safe_stem}_{backend}_{model_tag}_{mode}_{dpi}.json"


def _load_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cache(path: Path, data: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _render_and_ocr(pdf_path: str, page_num: int, dpi: int, mode: str) -> str:
    import fitz
    from utils.document_parser import _render_page_image
    from utils.vision import process_page_image
    from utils.llm_client import get_vision_llm

    doc = fitz.open(pdf_path)
    try:
        image = _render_page_image(doc[page_num - 1], dpi=dpi)
    finally:
        doc.close()
    return process_page_image(image, page_num, get_vision_llm(), mode=mode)


def _is_informative_page(text: str) -> bool:
    normalized = "".join(ch for ch in text if ch.isalnum())
    empty_markers = (
        "无可见文字",
        "图片为空白",
        "无任何文字内容",
        "无文字内容",
        "空白页",
    )
    if any(marker in text for marker in empty_markers):
        return False
    # Page headers alone should not become searchable knowledge.
    return len(normalized) > 20


def _delete_existing_source(source: str) -> int:
    import chromadb
    from config import CHROMA_PERSIST_DIR, COLLECTION_DOCUMENTS

    path = Path(CHROMA_PERSIST_DIR)
    if not path.exists():
        return 0
    client = chromadb.PersistentClient(path=str(path))
    try:
        collection = client.get_collection(COLLECTION_DOCUMENTS)
    except Exception:
        return 0
    before = collection.count()
    collection.delete(where={"source": source})
    return before - collection.count()


def main() -> int:
    args = _parse_args()
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"[ERROR] PDF not found: {pdf_path}", flush=True)
        return 2

    _configure_backend(args)
    if args.backend == "vllm":
        _check_vllm(args.base_url, args.api_key, args.model)

    import fitz
    from config import CHUNK_SIZE, COLLECTION_DOCUMENTS
    from core.vector_store import create_vectorstore_from_texts
    from utils.text_processor import clean_text, chunk_text

    doc = fitz.open(str(pdf_path))
    page_count = len(doc)
    doc.close()

    end_page = args.end_page or page_count
    start_page = max(1, args.start_page)
    end_page = min(page_count, end_page)
    pages = list(range(start_page, end_page + 1))

    model = args.model or os.getenv("VLLM_VISION_MODEL") or os.getenv("VISION_MODEL", "")
    cache_file = _cache_path(pdf_path, args.backend, model, args.mode, args.dpi)
    cache = {} if args.force_ocr else _load_cache(cache_file)
    cache = {page: text for page, text in cache.items() if "[视觉处理失败:" not in text}

    print(f"PDF: {pdf_path.name}", flush=True)
    print(f"Pages: {page_count}; target: {start_page}-{end_page}", flush=True)
    print(f"Backend: {args.backend}; model: {model or '(default)'}; mode: {args.mode}; dpi: {args.dpi}", flush=True)
    print(f"Cache: {cache_file}", flush=True)

    missing = [p for p in pages if str(p) not in cache]
    print(f"OCR cached: {len(pages) - len(missing)}; missing: {len(missing)}", flush=True)

    started = time.time()
    completed = 0
    if missing:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
            futures = {
                executor.submit(_render_and_ocr, str(pdf_path), page, args.dpi, args.mode): page
                for page in missing
            }
            for future in as_completed(futures):
                page = futures[future]
                try:
                    text = future.result()
                except Exception as exc:
                    text = f"\n--- 第{page}页 ---\n[视觉处理失败: {exc}]"
                cache[str(page)] = text
                completed += 1
                _save_cache(cache_file, cache)
                elapsed = time.time() - started
                print(
                    f"OCR {completed}/{len(missing)} page={page} chars={len(text)} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

    skipped_pages = [page for page in pages if not _is_informative_page(cache.get(str(page), ""))]
    ordered_text = "\n".join(
        cache[str(page)]
        for page in pages
        if str(page) in cache and _is_informative_page(cache[str(page)])
    )
    failed_pages = [page for page in pages if "[视觉处理失败:" in cache.get(str(page), "")]
    if failed_pages:
        _save_cache(cache_file, {page: text for page, text in cache.items() if "[视觉处理失败:" not in text})
        print(f"[ERROR] OCR failed pages, not ingesting: {failed_pages}", flush=True)
        return 4

    cleaned = clean_text(ordered_text)
    chunks = chunk_text(cleaned, mode="recursive")

    if not chunks:
        print("[ERROR] OCR produced no ingestible text.", flush=True)
        return 3

    if args.no_ingest:
        print(f"OCR chars: {len(cleaned)}", flush=True)
        print(f"Would ingest chunks: {len(chunks)}", flush=True)
        print(f"Skipped low-information pages: {len(skipped_pages)}", flush=True)
        if failed_pages:
            print(f"Failed pages: {failed_pages}", flush=True)
        return 0 if not failed_pages else 4

    if args.replace:
        deleted = _delete_existing_source(pdf_path.name)
        print(f"Deleted old chunks: {deleted}", flush=True)

    metadatas = [
        {
            "source": pdf_path.name,
            "type": ".pdf",
            "parser": "vision",
            "backend": args.backend,
            "vision_model": model,
            "vision_mode": args.mode,
            "chunk_size": CHUNK_SIZE,
            "page_range": f"{start_page}-{end_page}",
        }
        for _ in chunks
    ]
    create_vectorstore_from_texts(chunks, metadatas, collection_name=COLLECTION_DOCUMENTS)
    print(f"Ingested chunks: {len(chunks)}", flush=True)
    print(f"OCR chars: {len(cleaned)}", flush=True)
    print(f"Skipped low-information pages: {len(skipped_pages)}", flush=True)
    if failed_pages:
        print(f"Failed pages: {failed_pages}", flush=True)
    return 0 if not failed_pages else 4


if __name__ == "__main__":
    sys.exit(main())
