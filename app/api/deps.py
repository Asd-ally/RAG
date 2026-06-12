"""FastAPI 依赖注入"""

from __future__ import annotations

import logging

from app.core.rag_engine import get_rag_engine, RAGEngine

logger = logging.getLogger(__name__)


def get_rag() -> RAGEngine:
    """获取 RAG 引擎单例"""
    return get_rag_engine()


def get_kb_stats() -> dict:
    """获取知识库统计（带缓存）"""
    from core.kb_manager import get_kb_stats as _get_stats
    return _get_stats()
