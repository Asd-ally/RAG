"""幻觉检测 — 逐句验证生成答案在检索结果中是否有支撑"""

from __future__ import annotations

import logging
import re

import numpy as np

logger = logging.getLogger(__name__)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？\n])\s*")

DEFAULT_THRESHOLD = 0.55


def check_hallucination(
    answer: str,
    retrieved_docs: list[str],
    embeddings,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[dict]:
    """逐句验证生成答案

    Args:
        answer: LLM 生成的回答文本
        retrieved_docs: 检索到的文档块内容列表
        embeddings: Embedding 模型实例
        threshold: 相似度阈值，低于此值视为无支撑

    Returns:
        [{"sentence": "...", "supported": bool, "confidence": float, "best_match": "..."}, ...]
    """
    if not answer or not retrieved_docs:
        return []

    sentences = _split_sentences(answer)
    if len(sentences) <= 1:
        return []

    try:
        doc_embeddings = embeddings.embed_documents(retrieved_docs)
        sent_embeddings = embeddings.embed_documents(sentences)
    except Exception as exc:
        logger.warning("hallucination check embedding failed: %s", exc)
        return []

    results = []
    for i, sent_emb in enumerate(sent_embeddings):
        sent_vec = np.array(sent_emb)
        similarities = [
            float(np.dot(sent_vec, np.array(doc_emb)) /
                  (np.linalg.norm(sent_vec) * np.linalg.norm(np.array(doc_emb)) + 1e-8))
            for doc_emb in doc_embeddings
        ]

        max_idx = int(np.argmax(similarities))
        max_sim = float(similarities[max_idx])

        results.append({
            "sentence": sentences[i],
            "supported": max_sim >= threshold,
            "confidence": round(max_sim, 3),
            "best_match": retrieved_docs[max_idx][:200] if max_sim >= threshold else None,
        })

    unsupported = sum(1 for r in results if not r["supported"])
    if unsupported > 0:
        logger.info(
            "hallucination check: %d/%d sentences unsupported (threshold=%.2f)",
            unsupported, len(results), threshold,
        )

    return results


def annotate_answer(answer: str, report: list[dict]) -> str:
    """根据幻觉检测报告标注答案"""
    if not report:
        return answer

    annotated = answer
    for item in report:
        if not item["supported"]:
            sentence = item["sentence"]
            if sentence in annotated:
                annotated = annotated.replace(
                    sentence,
                    f"{sentence} ⚠️[可能不准确]",
                )

    return annotated


def _split_sentences(text: str) -> list[str]:
    """按句子边界拆分文本"""
    raw = SENTENCE_SPLIT_RE.split(text)
    return [s.strip() for s in raw if s.strip() and len(s.strip()) > 5]
