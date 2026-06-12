"""检索策略 — 向量检索 / 混合检索（BM25 + 向量），支持多 Collection

融合算法：RRF (Reciprocal Rank Fusion)，k=60
参考：https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
"""

import jieba
import re
from typing import Any
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import ConfigDict

from config import (
    FETCH_K,
    RETRIEVAL_SOURCE_DIVERSITY_ENABLED,
    RETRIEVAL_SOURCE_MAX_PER_SOURCE,
    TOP_K,
)

# RRF 常数，控制排名对最终分数的贡献强度
RRF_K = 60

_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)
_QUERY_STOPWORDS = {
    "根据", "请", "结合", "书中", "内容", "回答", "说明", "介绍", "一下",
    "什么", "怎么", "如何", "哪些", "以及", "是否", "可以",
    "普通", "心理", "理学", "心理学", "第六", "六版", "第六版",
    "这个", "那个", "一个", "一种", "我们", "你们", "他们",
    "的", "了", "和", "与", "或", "及", "在", "中", "是", "有", "为", "把", "对",
}

_QUERY_EXPANSIONS = {
    "感觉适应": ["视觉适应", "暗适应", "明适应", "感受性", "变化"],
}


def _tokenize_for_retrieval(text: str, *, filter_stopwords: bool = False) -> list[str]:
    """Tokenize Chinese text for BM25 retrieval, with optional query stopword filtering."""
    tokens = []
    for token in jieba.cut_for_search(text):
        token = token.strip().lower()
        if not token or not _TOKEN_RE.fullmatch(token):
            continue
        if filter_stopwords and token in _QUERY_STOPWORDS:
            continue
        if filter_stopwords and len(token) == 1 and "\u4e00" <= token <= "\u9fff":
            continue
        tokens.append(token)
    if tokens or not filter_stopwords:
        if filter_stopwords:
            for phrase, expansions in _QUERY_EXPANSIONS.items():
                if phrase in text:
                    tokens.extend(token for token in expansions if token not in tokens)
        return tokens
    return _tokenize_for_retrieval(text, filter_stopwords=False)


def _lexical_coverage_score(query_tokens: list[str], text: str) -> float:
    """Return how many distinct query tokens are explicitly present in a document."""
    terms = {token for token in query_tokens if len(token) >= 2}
    if not terms:
        return 0.0
    text_lower = text.lower()
    hits = sum(1 for token in terms if token in text_lower)
    return hits / len(terms)


def _contains_all_query_terms(query_tokens: list[str], text: str) -> bool:
    terms = {token for token in query_tokens if len(token) >= 2}
    if not terms:
        return False
    text_lower = text.lower()
    return all(token in text_lower for token in terms)


class HybridRetriever(BaseRetriever):
    """混合检索器：BM25 关键词 + 向量语义，RRF 融合，支持多 Collection"""

    vectorstores: list[Any]   # 多个 collection，需提供 Chroma-like 查询接口
    chunks: list[Document]
    k: int = TOP_K
    fetch_k: int = FETCH_K
    where_filter: dict | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(self, **data):
        super().__init__(**data)
        self._chunk_texts = [c.page_content for c in self.chunks]
        self._chunk_index = {text: i for i, text in enumerate(self._chunk_texts)}
        self._bm25 = BM25Okapi([_tokenize_for_retrieval(t) for t in self._chunk_texts])

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.retrieve(query, self.k)[0]

    def _vector_search_all(self, query: str) -> dict[int, float]:
        """跨所有 collection 执行向量检索，返回 {chunk_idx: score}"""
        scores = {}
        fetch_per_vs = max(self.k, self.fetch_k // max(1, len(self.vectorstores)))
        for vs in self.vectorstores:
            results = vs.similarity_search_with_score(
                query, k=fetch_per_vs, filter=self.where_filter
            )
            for doc, dist in results:
                idx = self._chunk_index.get(doc.page_content)
                if idx is not None:
                    score = 1.0 / (1.0 + dist)
                    if idx not in scores or score > scores[idx]:
                        scores[idx] = score
                else:
                    import logging
                    logging.getLogger(__name__).debug("chunk not found in index: %s", doc.page_content[:50])
        return scores

    def retrieve(self, query: str, k: int | None = None) -> tuple[list[Document], list[float]]:
        """RRF 融合检索：将 BM25 排名和向量排名通过倒数排序融合"""
        from utils.logging_setup import retrieve_info
        if k is None:
            k = self.k

        tokenized = _tokenize_for_retrieval(query, filter_stopwords=True)

        # BM25 关键词打分 → 只保留实际命中关键词的候选。
        # 零分文档如果参与 RRF，会因为全库默认排序获得虚假的排名贡献。
        bm25_raw = self._bm25.get_scores(tokenized)
        bm25_ranked = [
            i for i in sorted(range(len(bm25_raw)), key=lambda i: bm25_raw[i], reverse=True)
            if bm25_raw[i] > 0
        ]

        # 向量语义打分 → 按分数降序排名
        vector_scores = self._vector_search_all(query)
        vec_ranked = sorted(vector_scores.keys(), key=lambda i: vector_scores[i], reverse=True)

        # RRF 融合：对两个排名系统的每个位置累加 1/(k + rank)
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranked):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (RRF_K + rank + 1)
        for rank, idx in enumerate(vec_ranked):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (RRF_K + rank + 1)

        # 归一化到 [0, 1]，与向量检索分数范围对齐，使 SIMILARITY_THRESHOLD 通用
        max_score = 0.0
        if rrf_scores:
            max_score = max(rrf_scores.values())
            if max_score > 0:
                rrf_scores = {idx: s / max_score for idx, s in rrf_scores.items()}

        if rrf_scores and tokenized:
            for idx in list(rrf_scores):
                coverage = _lexical_coverage_score(tokenized, self.chunks[idx].page_content)
                rrf_scores[idx] += coverage * 0.25
            boosted_max = max(rrf_scores.values())
            if boosted_max > 0:
                rrf_scores = {idx: s / boosted_max for idx, s in rrf_scores.items()}

        ranked_idx = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)
        exact_coverage_idx = [
            idx for idx in ranked_idx
            if _contains_all_query_terms(tokenized, self.chunks[idx].page_content)
        ]
        if exact_coverage_idx:
            exact_set = set(exact_coverage_idx)
            ranked_idx = exact_coverage_idx + [idx for idx in ranked_idx if idx not in exact_set]
        scoped_idx = _filter_ranked_indices_by_source_scope(query, ranked_idx, self.chunks, k)
        if scoped_idx:
            ranked_idx = scoped_idx
        if RETRIEVAL_SOURCE_DIVERSITY_ENABLED:
            sorted_idx = _select_source_diverse(
                ranked_idx,
                self.chunks,
                k=k,
                max_per_source=RETRIEVAL_SOURCE_MAX_PER_SOURCE,
            )
        else:
            sorted_idx = ranked_idx[:k]
        retrieve_info(
            "hybrid retrieve", query=query[:50], bm25_candidates=len(bm25_ranked),
            vec_candidates=len(vec_ranked), rrf_fused=len(rrf_scores),
            max_rrf=f"{max_score:.3f}", returned=k,
        )
        return [self.chunks[i] for i in sorted_idx], [rrf_scores[i] for i in sorted_idx]


def create_retriever(
    vectorstores: list[Any] | Any,
    chunks: list[Document] | None = None,
    mode: str = "vector",
    top_k: int = TOP_K,
    fetch_k: int = FETCH_K,
    where_filter: dict | None = None,
) -> BaseRetriever:
    """
    创建检索器

    Args:
        vectorstores: 单个或多个 Chroma 向量库（多 Collection）
        chunks: 文档块列表（混合检索时需要）
        mode: "vector" | "hybrid"
        top_k: 返回结果数
        where_filter: ChromaDB 元数据过滤条件
    """
    if not isinstance(vectorstores, list):
        vectorstores = [vectorstores]

    if mode == "hybrid" and chunks:
        return HybridRetriever(vectorstores=vectorstores, chunks=chunks, k=top_k, fetch_k=fetch_k,
                               where_filter=where_filter)

    # 向量模式：多 collection 取首个（as_retriever 不支持多 collection）
    # 实际向量检索走 _retrieve 中的多 collection 路径
    search_kwargs = {"k": top_k}
    if where_filter:
        search_kwargs["filter"] = where_filter
    return vectorstores[0].as_retriever(search_kwargs=search_kwargs)


def _select_source_diverse(
    ranked_idx: list[int],
    chunks: list[Document],
    *,
    k: int,
    max_per_source: int,
) -> list[int]:
    """Select top indices while capping repeated sources, then backfill if needed."""
    selected: list[int] = []
    counts: dict[str, int] = {}

    for idx in ranked_idx:
        source = str((chunks[idx].metadata or {}).get("source", "?"))
        if counts.get(source, 0) >= max_per_source:
            continue
        selected.append(idx)
        counts[source] = counts.get(source, 0) + 1
        if len(selected) >= k:
            return selected

    for idx in ranked_idx:
        if idx not in selected:
            selected.append(idx)
            if len(selected) >= k:
                break
    return selected


def _filter_ranked_indices_by_source_scope(
    query: str,
    ranked_idx: list[int],
    chunks: list[Document],
    k: int,
) -> list[int]:
    allowed = _infer_allowed_source_keywords(query)
    if not allowed:
        return []
    filtered = [
        idx for idx in ranked_idx
        if _source_matches_keywords(str((chunks[idx].metadata or {}).get("source", "")), allowed)
    ]
    if len(filtered) < min(k, len(ranked_idx)):
        return []
    return filtered


def _infer_allowed_source_keywords(query: str) -> tuple[str, ...]:
    q = query.lower()
    psychology_terms = (
        "普通心理学", "心理学", "感觉", "知觉", "记忆", "意识", "暗适应", "明适应",
        "视觉适应", "感受性", "韦克斯勒", "彭聃龄", "陈宝国",
    )
    rag_terms = (
        "rag", "ofd", "向量", "嵌入", "检索", "重排", "rerank", "解析", "文档解析",
        "数据预处理", "文本生成", "大模型", "幻觉", "召回",
    )
    park_terms = (
        "园区", "停车", "地铁", "食堂", "健身房", "班车", "创景路", "月租", "访客",
        "网速", "配套设施",
    )
    company_terms = (
        "公司", "新智惠想", "员工", "部门", "负责人", "职位", "职务", "邮箱", "产品",
        "组织架构", "技术栈", "报销", "差旅", "审批", "入职", "转正", "老板", "ceo",
        "愿景", "主营", "业务", "ai战略", "办公地址", "人数",
    )

    if any(term in q for term in psychology_terms):
        return ("普通心理学",)
    if any(term in q for term in rag_terms):
        return ("rag.docx", "内部分享RAG", "1.ofd", "新智惠想公司介绍")
    if any(term in q for term in park_terms):
        return ("knowledge.txt", "新智惠想公司介绍", "公司员工手册")
    if any(term in q for term in ("老板", "ceo", "首席执行官", "董事长", "总经理")):
        return ("公司员工手册", "新智惠想公司介绍")
    if "未来" in q and any(term in q for term in ("技术", "方向", "战略", "公司")):
        return ("新智惠想公司介绍",)
    if ("方向" in q or "战略" in q) and any(term in q for term in ("技术", "ai", "公司")):
        return ("新智惠想公司介绍", "公司员工手册")
    if any(term in q for term in ("报销", "差旅", "审批")):
        return ("公司员工手册", "公司数据报表")
    if any(term in q for term in ("办公地址", "在哪里", "在哪", "地址")) and any(term in q for term in ("公司", "新智惠想")):
        return ("公司员工手册", "knowledge.txt", "新智惠想公司介绍")
    if any(term in q for term in company_terms):
        return ("公司员工手册", "公司数据报表", "新智惠想公司介绍")
    return ()


def _source_matches_keywords(source: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in source for keyword in keywords)
