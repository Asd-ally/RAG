"""查询扩展 — Multi-Query 改写 + 关键词提取，提升检索召回率"""

from __future__ import annotations
from langchain_core.messages import HumanMessage
from config import QUERY_EXPANSION_COUNT


EXPAND_PROMPT = (
    "你是一个查询改写助手。请将以下问题改写成{count}个意思相同但表述不同的版本，"
    "每行一个，不要编号，不要解释。尽量使用不同的关键词和句式：\n\n"
    "原始问题：{query}"
)


def expand_query(query: str, llm, count: int = QUERY_EXPANSION_COUNT) -> list[str]:
    """用 LLM 将查询改写为多个变体，提升检索覆盖率"""
    prompt = EXPAND_PROMPT.format(query=query, count=count)
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        lines = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
        # 去重，去除与原始完全相同的
        expanded = []
        for q in lines:
            clean = q.lstrip("0123456789. -•)> ").strip()
            if clean and clean != query and clean not in expanded:
                expanded.append(clean)
        return [query] + expanded[:count]
    except Exception:
        return [query]  # 降级：返回原始查询
