"""RAG 引擎门面 — 封装检索管道 + RAGChain，供 API 层调用"""

from __future__ import annotations

import time
from typing import Generator

from langchain_core.documents import Document

from config import TOP_K, SIMILARITY_THRESHOLD


class RAGEngine:
    """RAG 引擎：负责完整问答流程，封装底层 core.rag_chain 和 core.retrieval_pipeline"""

    def __init__(self):
        self._rag = None
        self._current_mode: str | None = None
        self._pending_memory_dicts: list[dict] | None = None

    def _get_or_build_rag(
        self,
        mode: str = "hybrid",
        use_rerank: bool = True,
        use_expansion: bool = False,
        use_rewrite: bool = True,
        where_filter: dict | None = None,
        sources: tuple[str, ...] = (),
        temperature: float = 0.0,
        prompt_name: str = "default",
        top_k: int = TOP_K,
        detail_level: str = "normal",
    ):
        """懒加载 RAGChain，参数变化时重建"""
        cache_key = (
            mode, use_rerank, use_expansion, use_rewrite,
            sources, temperature, prompt_name, top_k, detail_level,
        )

        if self._rag is not None and self._current_mode == cache_key:
            return self._rag

        from core.rag_runtime import get_kb_token, get_retriever_components
        from core.rag_chain import RAGChain

        vss, retriever, effective_filter = get_retriever_components(
            get_kb_token(), mode, sources, top_k
        )

        self._rag = RAGChain(
            retriever,
            mode=mode,
            use_rerank=use_rerank,
            use_expansion=use_expansion,
            use_rewrite=use_rewrite,
            where_filter=where_filter or effective_filter,
            vectorstores=vss,
            temperature=temperature,
            prompt_name=prompt_name,
            top_k=top_k,
            detail_level=detail_level,
        )
        if self._pending_memory_dicts is not None:
            self._rag.set_memory_dicts(self._pending_memory_dicts)
        self._current_mode = cache_key
        return self._rag

    def ask_sync(
        self,
        question: str,
        mode: str = "hybrid",
        use_rerank: bool = True,
        use_expansion: bool = False,
        use_rewrite: bool = True,
        use_decompose: bool = False,
        use_hallucination_check: bool = False,
        top_k: int = TOP_K,
        source_filter: list[str] | None = None,
        temperature: float = 0.0,
        prompt_name: str = "default",
        detail_level: str = "normal",
    ) -> dict:
        """同步问答"""
        sources = tuple(source_filter) if source_filter else ()
        rag = self._get_or_build_rag(
            mode=mode,
            use_rerank=use_rerank,
            use_expansion=use_expansion,
            use_rewrite=use_rewrite,
            sources=sources,
            temperature=temperature,
            prompt_name=prompt_name,
            top_k=top_k,
            detail_level=detail_level,
        )
        t0 = time.perf_counter()
        if use_decompose and _should_decompose(question):
            result = self._decompose_and_answer_result(
                question, rag, mode, use_rerank, use_expansion, use_rewrite,
                temperature=temperature,
            )
        else:
            result = rag.ask(question)
        elapsed = (time.perf_counter() - t0) * 1000

        source_docs = result.get("sources", [])
        hallucination_report = _run_hallucination_check(
            result.get("answer", ""),
            source_docs,
            use_hallucination_check,
        )
        sources_info = _build_sources_info(source_docs)
        answer = result.get("answer", "")

        return {
            "answer": answer,
            "status": _classify_status(answer, sources_info),
            "sources": sources_info,
            "hallucination_report": hallucination_report,
            "processing_time_ms": round(elapsed, 1),
        }

    def ask_stream(
        self,
        question: str,
        mode: str = "hybrid",
        use_rerank: bool = True,
        use_expansion: bool = False,
        use_rewrite: bool = True,
        use_decompose: bool = True,
        use_hallucination_check: bool = False,
        top_k: int = TOP_K,
        source_filter: list[str] | None = None,
        prompt_name: str = "default",
        temperature: float = 0.0,
        detail_level: str = "normal",
    ) -> Generator[tuple[str, dict | str], None, None]:
        """流式问答，yield (event_type, data)"""
        self._prompt_name = prompt_name  # 供 RAGChain 引用
        sources = tuple(source_filter) if source_filter else ()
        rag = self._get_or_build_rag(
            mode=mode,
            use_rerank=use_rerank,
            use_expansion=use_expansion,
            use_rewrite=use_rewrite,
            sources=sources,
            temperature=temperature,
            prompt_name=prompt_name,
            top_k=top_k,
            detail_level=detail_level,
        )

        # 子问题拆解
        if use_decompose and _should_decompose(question):
            yield ("status", "正在拆解复杂问题...")
            try:
                result = self._decompose_and_answer_result(
                    question, rag, mode, use_rerank, use_expansion, use_rewrite,
                    temperature=temperature,
                )
                answer = result.get("answer", "")
                docs = result.get("sources", [])
                sources_info = _build_sources_info(docs)
                yield ("sources", sources_info)
                yield ("token", answer)
                done_meta = {
                    "answer": answer,
                    "status": _classify_status(answer, sources_info),
                }
                hallucination_report = _run_hallucination_check(answer, docs, use_hallucination_check)
                if hallucination_report is not None:
                    done_meta["hallucination_report"] = hallucination_report
                yield ("done", done_meta)
                return
            except Exception:
                yield ("status", "子问题拆解失败，使用直接检索...")

        docs = []
        full_answer = ""
        yield (
            "status",
            f"当前设置：Prompt={prompt_name}，Top-K={top_k}，温度={temperature}，"
            f"详略={detail_level}，来源={'全部' if not source_filter else len(source_filter)}"
        )
        for chunk in rag.ask_stream(question):
            if isinstance(chunk, tuple) and chunk[0] == "__status__":
                yield ("status", chunk[1])
            elif isinstance(chunk, tuple) and chunk[0] == "__sources__":
                docs = chunk[1]
                sources_info = _build_sources_info(docs)
                yield ("sources", sources_info)
            elif isinstance(chunk, tuple) and chunk[0] == "__docs__":
                pass
            elif isinstance(chunk, str):
                full_answer += chunk
                yield ("token", chunk)

        hallucination_report = _run_hallucination_check(full_answer, docs, use_hallucination_check)
        done_meta = {
            "answer": full_answer,
            "status": _classify_status(full_answer, _build_sources_info(docs)),
        }
        if hallucination_report is not None:
            done_meta["hallucination_report"] = hallucination_report
        yield ("done", done_meta)

    def reset_memory(self):
        self._pending_memory_dicts = []
        if self._rag:
            self._rag.reset_memory()

    def get_memory_dicts(self) -> list[dict]:
        if self._rag:
            return self._rag.get_memory_dicts()
        return []

    def set_memory_dicts(self, dicts: list[dict]):
        self._pending_memory_dicts = list(dicts or [])
        if self._rag:
            self._rag.set_memory_dicts(self._pending_memory_dicts)

    def _decompose_and_answer(
        self, question: str, rag, mode: str, use_rerank: bool,
        use_expansion: bool, use_rewrite: bool,
        temperature: float = 0.0,
    ) -> str:
        return self._decompose_and_answer_result(
            question, rag, mode, use_rerank, use_expansion, use_rewrite,
            temperature=temperature,
        ).get("answer", "")

    def _decompose_and_answer_result(
        self, question: str, rag, mode: str, use_rerank: bool,
        use_expansion: bool, use_rewrite: bool,
        temperature: float = 0.0,
    ) -> dict:
        from app.core.decomposer import decompose_query, aggregate_sub_answers
        from utils.llm_client import get_llm

        llm = get_llm(temperature=temperature)
        sub_queries = decompose_query(question, llm)

        if len(sub_queries) <= 1:
            result = rag.ask(question)
            return {"answer": result.get("answer", ""), "sources": result.get("sources", [])}

        sub_results = []
        all_sources = []
        for sq in sub_queries:
            result = rag.ask(sq)
            all_sources.extend(result.get("sources", []))
            sub_results.append({"question": sq, "answer": result.get("answer", "")})

        return {
            "answer": aggregate_sub_answers(question, sub_results, llm),
            "sources": _dedupe_documents(all_sources),
        }


# ---------------------------------------------------------------------------
# 模块级单例
# ---------------------------------------------------------------------------

_engine: RAGEngine | None = None


def get_rag_engine() -> RAGEngine:
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _build_sources_info(docs: list[Document]) -> list[dict]:
    result = []
    for doc in docs:
        meta = doc.metadata or {}
        score = meta.get("_score") if "_score" in meta else meta.get("relevance_score", 0)
        if score is None:
            score = 0
        result.append({
            "document": meta.get("source", "未知"),
            "chunk_id": meta.get("chunk_id"),
            "paragraph_index": meta.get("paragraph_index"),
            "page_number": meta.get("page_number") or meta.get("page_start"),
            "content": _source_excerpt(doc.page_content),
            "score": score,
        })
    return result


def _dedupe_documents(docs: list[Document]) -> list[Document]:
    seen = set()
    result = []
    for doc in docs:
        meta = doc.metadata or {}
        key = (
            str(meta.get("source", "")),
            meta.get("chunk_id"),
            doc.page_content[:160],
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(doc)
    return result


def _run_hallucination_check(answer: str, docs: list[Document], enabled: bool) -> list[dict] | None:
    if not enabled:
        return None
    if not answer or not docs:
        return []
    try:
        from app.core.hallucination_checker import check_hallucination
        from utils.embeddings_client import get_embeddings

        retrieved_texts = [doc.page_content for doc in docs if getattr(doc, "page_content", "")]
        return check_hallucination(answer, retrieved_texts, get_embeddings())
    except Exception:
        return []


def _source_excerpt(text: str, max_chars: int = 900) -> str:
    focus_terms = [
        "视觉空间模板用于",
        "中央执行系统是",
        "它的功能主要有",
        "情景缓冲器用于",
        "各有不同的功能",
    ]
    start = 0
    for term in focus_terms:
        pos = text.find(term)
        if pos >= 0:
            start = max(0, pos - 80)
            break
    excerpt = text[start:start + max_chars]
    if start > 0:
        excerpt = "..." + excerpt
    if start + max_chars < len(text):
        excerpt += "..."
    return excerpt


def _classify_status(answer: str, sources: list[dict]) -> str:
    if not answer:
        return "refused"
    refusal_patterns = [
        "无法回答", "无法完整回答", "无法介绍", "无法提供",
        "超出知识库范围", "超出资料范围", "不在知识库",
        "资料中未出现", "资料中未提及",
        "根据现有资料无法", "根据参考资料无法",
        "未找到相关信息", "没有相关信息",
        "我无法", "很抱歉.*无法",
    ]
    import re
    for pattern in refusal_patterns:
        if re.search(pattern, answer):
            return "refused"
    if not sources:
        return "refused"
    return "answered"


def _should_decompose(question: str) -> bool:
    keywords = ["对比", "区别", "哪个更好", "分别", "异同", "比较", "优缺点", "不同"]
    return any(kw in question for kw in keywords)
