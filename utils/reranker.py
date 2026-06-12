"""Reranker — Cross-Encoder 打分 / LLM 打分 / BM25 降级 + MMR 多样性去重"""

from __future__ import annotations
import re, logging
from dataclasses import dataclass
from typing import Callable

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from config import CROSS_ENCODER_MODEL, CROSS_ENCODER_TOP_N, RERANK_TOP_N, RERANK_API_ENABLED, RERANK_API_MODEL, API_KEY, API_BASE

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "的", "了", "和", "与", "或", "及", "在", "是", "有", "没有", "什么",
    "哪里", "哪儿", "怎么", "如何", "多少", "一个", "这个", "那个", "请",
    "吗", "呢", "啊", "吧", "？", "?", "，", ",", "。", ".", "：", ":",
}


@dataclass(frozen=True)
class RankedDocument:
    content: str
    score: float
    rank: int


BATCH_PROMPT = (
    "评估以下{count}个文档与问题的相关性，为每个文档打0-10的整数分。"
    "严格按格式输出：文档编号:分数（每行一个），不要任何解释。\n\n"
    "问题：{query}\n\n"
    "{documents}"
)

# ------ 本地 Cross-Encoder（懒加载） ------

_cross_encoder = None


def _get_cross_encoder():
    """懒加载 cross-encoder 模型，首次调用时下载"""
    global _cross_encoder
    if _cross_encoder is None and CROSS_ENCODER_MODEL:
        try:
            import os as _os
            _os.environ.setdefault("HF_HUB_OFFLINE", "1")
            _os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from sentence_transformers import CrossEncoder
            _cross_encoder = CrossEncoder(
                CROSS_ENCODER_MODEL, local_files_only=True
            )
            logger.info("Cross-Encoder 模型加载完成: %s", CROSS_ENCODER_MODEL)
        except Exception as e:
            logger.warning("Cross-Encoder 加载失败 (%s)，将使用降级方案", e)
            _cross_encoder = False  # 标记为失败，不再重试
    return _cross_encoder if _cross_encoder and _cross_encoder is not False else None


def _cross_encoder_score(query: str, documents: list[str]) -> list[tuple[str, float]]:
    """Cross-Encoder 打分 — 本地模型，零 API 成本"""
    model = _get_cross_encoder()
    if model is None:
        raise RuntimeError("Cross-Encoder 不可用")

    pairs = [(query, doc) for doc in documents]
    scores = model.predict(pairs, show_progress_bar=False)
    # 归一化到 [0, 1]
    if scores.max() > scores.min():
        scores = (scores - scores.min()) / (scores.max() - scores.min())
    else:
        scores = np.ones_like(scores) * 0.5
    return [(doc, float(s)) for doc, s in zip(documents, scores)]


def _dashscope_rerank_url() -> str:
    """Build the DashScope native rerank endpoint from the configured API base."""
    base = API_BASE.rstrip("/")
    if "dashscope.aliyuncs.com" in base:
        return "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    return f"{base}/rerank"


def _parse_rerank_results(data: dict, documents: list[str]) -> list[tuple[str, float]] | None:
    """Parse DashScope native and OpenAI-compatible rerank response shapes."""
    results = data.get("results")
    if results is None:
        output = data.get("output") or {}
        results = output.get("results")
    if not results:
        return None

    scored = []
    seen: set[int] = set()
    for r in results:
        idx = r.get("index", r.get("document_index", -1))
        score = r.get("relevance_score", r.get("score", 0.0))
        if 0 <= idx < len(documents):
            scored.append((documents[idx], float(score)))
            seen.add(idx)

    if not scored:
        return None

    min_score = min((s for _, s in scored), default=0.0)
    for i, doc in enumerate(documents):
        if i not in seen:
            scored.append((doc, min_score * 0.5))
    return scored


def _api_rerank_score(query: str, documents: list[str]) -> list[tuple[str, float]] | None:
    """API Reranker 打分 — DashScope native text-rerank, with local fallback on failure."""
    if not RERANK_API_ENABLED or not RERANK_API_MODEL or not API_BASE:
        return None

    import httpx
    url = _dashscope_rerank_url()

    try:
        resp = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": RERANK_API_MODEL,
                "input": {
                    "query": query,
                    "documents": documents,
                },
                "parameters": {
                    "top_n": len(documents),
                    "return_documents": False,
                },
            },
            timeout=30.0,
        )
        resp.raise_for_status()
    except Exception as exc:
        logger.warning("API reranker call failed: %s, falling back", exc)
        return None

    try:
        data = resp.json()
    except Exception as exc:
        logger.warning("API reranker invalid JSON: %s", exc)
        return None

    scored = _parse_rerank_results(data, documents)
    if scored is None:
        return None
    logger.debug("API reranker scored %d documents", len(scored))
    return scored


# ------ 公开 API ------


def rerank(
    query: str,
    documents: list[str],
    top_n: int | None = None,
    llm=None,
    use_cross_encoder: bool = True,
) -> list[RankedDocument]:
    """对文档列表重排序。优先级：API Reranker > Cross-Encoder > LLM > BM25"""
    if not documents:
        return []

    if top_n is None:
        top_n = RERANK_TOP_N

    # 候选过多时先截断，减少 reranker 开销
    if len(documents) > CROSS_ENCODER_TOP_N:
        pre_scored = _bm25_score(query, documents)
        pre_scored.sort(key=lambda x: x[1], reverse=True)
        documents = [d for d, _ in pre_scored[:CROSS_ENCODER_TOP_N]]

    # 1) API Reranker（仅在启用高级重排时调用）
    api_scored = _api_rerank_score(query, documents) if use_cross_encoder else None
    if api_scored is not None:
        scored = api_scored
    # 2) Cross-Encoder（本地，次选）
    elif use_cross_encoder and CROSS_ENCODER_MODEL and _get_cross_encoder() is not None:
        try:
            scored = _cross_encoder_score(query, documents)
        except Exception:
            scored = _bm25_score(query, documents)
    # 3) LLM 批处理打分
    elif llm is not None:
        try:
            scored = _batch_llm_score(query, documents, llm)
        except Exception:
            scored = _bm25_score(query, documents)
    # 4) BM25 降级
    else:
        scored = _bm25_score(query, documents)

    scored.sort(key=lambda x: x[1], reverse=True)
    return [RankedDocument(content=doc, score=s, rank=i)
            for i, (doc, s) in enumerate(scored[:top_n], 1)]


def mmr_diversify(
    query: str,
    documents: list[str],
    scores: list[float],
    top_n: int = 5,
    lambda_: float = 0.7,
    sim_fn: Callable[[str, str], float] | None = None,
) -> list[int]:
    """MMR 多样性去重：在保持相关性的同时淘汰冗余块。"""
    if len(documents) <= top_n:
        return list(range(len(documents)))

    if sim_fn is None:
        sim_fn = _jaccard_similarity

    selected: list[int] = []
    remaining = list(range(len(documents)))

    best = max(remaining, key=lambda i: scores[i])
    selected.append(best)
    remaining.remove(best)

    while len(selected) < top_n and remaining:
        mmr_scores = []
        for i in remaining:
            relevance = scores[i]
            max_redundancy = max(sim_fn(documents[i], documents[j]) for j in selected)
            mmr_scores.append(lambda_ * relevance - (1 - lambda_) * max_redundancy)
        best = remaining[mmr_scores.index(max(mmr_scores))]
        selected.append(best)
        remaining.remove(best)

    return selected


# ------ 内部打分 ------

def _batch_llm_score(query: str, documents: list[str], llm) -> list[tuple[str, float]]:
    """单次 LLM 调用批量打分"""
    from langchain_core.messages import HumanMessage

    doc_block = "\n".join(f"文档{i+1}：{doc}" for i, doc in enumerate(documents))
    prompt = BATCH_PROMPT.format(count=len(documents), query=query, documents=doc_block)
    response = llm.invoke([HumanMessage(content=prompt)])
    text = response.content if hasattr(response, "content") else str(response)

    scored = [(doc, 0.0) for doc in documents]

    for line in text.strip().split("\n"):
        match = re.match(r".*?(\d+)[:\s]*(\d+)", line.strip())
        if match:
            idx = int(match.group(1)) - 1
            score = min(int(match.group(2)), 10) / 10.0
            if 0 <= idx < len(scored):
                scored[idx] = (documents[idx], score)

    return scored


def _tokenize(text: str) -> list[str]:
    tokens = []
    for word in jieba.cut(text):
        word = word.strip().lower()
        if not word or word in _STOPWORDS:
            continue
        if len(word) == 1 and not word.isascii():
            continue
        tokens.append(word)
    return tokens


def token_overlap_count(query: str, document: str) -> int:
    """Count effective query tokens present in a document."""
    query_tokens = set(_tokenize(query))
    if not query_tokens:
        return 0
    doc_tokens = set(_tokenize(document))
    return len(query_tokens & doc_tokens)


def token_count(text: str) -> int:
    """Count effective tokens after the same BM25 normalization."""
    return len(set(_tokenize(text)))


def _bm25_score(query: str, documents: list[str]) -> list[tuple[str, float]]:
    """BM25 关键词打分 — 无 API 调用，作为默认/降级方案"""
    if not documents:
        return []

    tokenized_docs = [_tokenize(d) for d in documents]
    tokenized_query = _tokenize(query)
    bm25 = BM25Okapi(tokenized_docs)
    raw = bm25.get_scores(tokenized_query)
    raw_max = raw.max() if len(raw) > 0 and raw.max() > 0 else 1.0
    return [(doc, float(s / raw_max)) for doc, s in zip(documents, raw)]


def _jaccard_similarity(a: str, b: str) -> float:
    """Jaccard 相似度 — 用于 MMR 去重，零 API 成本"""
    set_a = set(_tokenize(a))
    set_b = set(_tokenize(b))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)
