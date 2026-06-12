"""Lazy exports for utility helpers.

Avoid importing LLM, embedding, OCR and reranker dependencies until callers
actually request the related helper.
"""

from importlib import import_module

_EXPORTS = {
    "get_llm": ("utils.llm_client", "get_llm"),
    "get_embeddings": ("utils.embeddings_client", "get_embeddings"),
    "get_cache_stats": ("utils.embeddings_client", "get_cache_stats"),
    "parse_document": ("utils.document_parser", "parse_document"),
    "PARSERS": ("utils.document_parser", "PARSERS"),
    "clean_text": ("utils.text_processor", "clean_text"),
    "chunk_text": ("utils.text_processor", "chunk_text"),
    "rerank": ("utils.reranker", "rerank"),
    "RankedDocument": ("utils.reranker", "RankedDocument"),
    "expand_query": ("utils.query_expander", "expand_query"),
    "describe_image": ("utils.vision", "describe_image"),
    "ocr_image": ("utils.vision", "ocr_image"),
    "process_page_image": ("utils.vision", "process_page_image"),
    "process_page_images_batch": ("utils.vision", "process_page_images_batch"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'utils' has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
