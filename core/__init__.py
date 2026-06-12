"""Lazy exports for core modules.

Keeping this package lightweight avoids importing the full RAG stack when a
small helper such as kb_manager is enough.
"""

_EXPORTS = {
    "create_vectorstore": ("core.vector_store", "create_vectorstore"),
    "create_vectorstore_from_texts": ("core.vector_store", "create_vectorstore_from_texts"),
    "load_vectorstore": ("core.vector_store", "load_vectorstore"),
    "get_collection_stats": ("core.vector_store", "get_collection_stats"),
    "HybridRetriever": ("core.retriever", "HybridRetriever"),
    "create_retriever": ("core.retriever", "create_retriever"),
    "RetrievalPipeline": ("core.retrieval_pipeline", "RetrievalPipeline"),
    "RAGChain": ("core.rag_chain", "RAGChain"),
    "get_kb_stats": ("core.kb_manager", "get_kb_stats"),
    "delete_document": ("core.kb_manager", "delete_document"),
    "clear_knowledge_base": ("core.kb_manager", "clear_knowledge_base"),
    "get_document_preview": ("core.kb_manager", "get_document_preview"),
    "add_faq_entry": ("core.kb_manager", "add_faq_entry"),
    "list_faq_entries": ("core.kb_manager", "list_faq_entries"),
    "delete_faq_entry": ("core.kb_manager", "delete_faq_entry"),
    "get_available_sources": ("core.kb_manager", "get_available_sources"),
    "_load_vs": ("core.kb_manager", "_load_vs"),
    "_load_all_collections": ("core.kb_manager", "_load_all_collections"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'core' has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    from importlib import import_module

    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
