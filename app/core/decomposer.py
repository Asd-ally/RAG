"""子问题拆解 — 复杂对比类问题先拆后检索"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)

DECOMPOSE_PROMPT = """你是一个问题分析助手。判断以下问题是否为复杂问题（需要对比/多维度分析/分别讨论多个对象）。

如果是复杂问题，请将问题拆分为 2-5 个独立子问题，每个子问题可单独检索和回答。
每行一个子问题，不要编号，不要解释。

如果不是复杂问题（简单事实查询、单对象提问），直接返回原问题。

问题：{query}"""


def decompose_query(query: str, llm) -> list[str]:
    """将复杂问题拆解为独立子问题

    触发条件：问题中含对比/多维度关键词
    降级策略：LLM 调用失败时返回原问题
    """
    if not _should_decompose(query):
        return [query]

    prompt = DECOMPOSE_PROMPT.format(query=query)

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content if hasattr(response, "content") else str(response)
        lines = [line.strip().lstrip("0123456789. -•)> ").strip()
                 for line in content.strip().split("\n") if line.strip()]

        sub_queries = [line for line in lines if line and len(line) > 3]

        if len(sub_queries) <= 1:
            return [query]

        logger.info("decomposed '%s' into %d sub-queries: %s", query[:50], len(sub_queries), sub_queries)
        return sub_queries

    except Exception as exc:
        logger.warning("decompose failed: %s, falling back to original query", exc)
        return [query]


def aggregate_sub_answers(original_query: str, sub_results: list[dict], llm) -> str:
    """汇总子问题答案，生成综合回答"""
    if len(sub_results) == 1:
        return sub_results[0].get("answer", "")

    parts = []
    for i, sr in enumerate(sub_results, 1):
        parts.append(f"子问题{i}：{sr['question']}\n回答：{sr['answer']}")

    context = "\n\n".join(parts)

    prompt = f"""基于以下子问题的回答，对原始问题给出综合回答。

原始问题：{original_query}

{context}

请综合以上信息，给出清晰、完整的对比分析回答。"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content if hasattr(response, "content") else str(response)
    except Exception as exc:
        logger.warning("aggregate failed: %s", exc)
        return "\n\n".join(sr.get("answer", "") for sr in sub_results)


def _should_decompose(query: str) -> bool:
    """判断是否需要拆解"""
    keywords = [
        "对比", "区别", "哪个更好", "分别", "异同", "比较",
        "优缺点", "不同", "差异", "哪个更", "比较一下",
        "从.*方面", "多维度", "综合", "对比分析",
    ]
    import re
    for kw in keywords:
        if re.search(kw, query):
            return True
    return False
