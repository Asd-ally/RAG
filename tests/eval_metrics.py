"""Shared evaluation metrics for RAG retrieval and generation quality."""

from __future__ import annotations

import math
from typing import Sequence


def mrr(relevance: Sequence[int]) -> float:
    """Mean Reciprocal Rank — position of the first relevant document.

    relevance: list of 0/1 per rank position (e.g. [0, 1, 0] → MRR = 1/2).
    """
    for i, rel in enumerate(relevance, 1):
        if rel:
            return 1.0 / i
    return 0.0


def ndcg(relevance: Sequence[int], k: int | None = None) -> float:
    """Normalized Discounted Cumulative Gain at k.

    relevance: graded relevance scores (higher = more relevant).
    """
    if k is not None:
        relevance = relevance[:k]
    if not relevance:
        return 0.0

    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevance))
    ideal = sorted(relevance, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def top_k_accuracy(
    retrieved_sources: list[str],
    expected_sources: set[str],
    k: int = 1,
) -> bool:
    """Check if any of the expected sources appear in the top-k results."""
    return bool(set(retrieved_sources[:k]) & expected_sources)


def source_recall(
    retrieved_sources: list[str],
    expected_sources: set[str],
    k: int = 3,
) -> float:
    """Fraction of expected sources found in top-k results."""
    if not expected_sources:
        return 1.0
    top_k_set = set(retrieved_sources[:k])
    return len(top_k_set & expected_sources) / len(expected_sources)


def binary_relevance(
    retrieved_sources: list[str],
    expected_sources: set[str],
) -> list[int]:
    """Return binary relevance list for each retrieved document position."""
    return [1 if src in expected_sources else 0 for src in retrieved_sources]
