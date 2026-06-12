"""Manual retrieval evaluation with MRR / NDCG / Recall metrics.

Run explicitly:
    python tests/integration_retrieval_eval.py

Loads eval queries from tests/eval_queries.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document

from config import COLLECTION_DOCUMENTS, TOP_K
from core import create_retriever, load_vectorstore
from tests.eval_metrics import (
    binary_relevance,
    mrr,
    ndcg,
    source_recall,
    top_k_accuracy,
)

EVAL_FILE = Path(__file__).resolve().parent / "eval_queries.json"


def _load_queries():
    with open(EVAL_FILE, encoding="utf-8") as f:
        data = json.load(f)
    return data["retrieval"]


def _load_docs():
    vs = load_vectorstore(collection_name=COLLECTION_DOCUMENTS)
    data = vs.get(limit=vs._collection.count())
    docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(data["documents"], data["metadatas"])
    ]
    return vs, docs


def evaluate(mode: str):
    vs, docs = _load_docs()
    retriever = create_retriever(vs, docs, mode=mode, top_k=TOP_K)
    queries = _load_queries()

    top1_correct = 0
    top3_correct = 0
    recall_sum = 0.0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    rows = []

    for item in queries:
        if mode == "hybrid":
            got_docs, scores = retriever.retrieve(item["q"], k=TOP_K)
        else:
            got_docs = retriever.invoke(item["q"])
            scores = [0.0] * len(got_docs)
        sources = [doc.metadata.get("source", "?") for doc in got_docs]
        expected = set(item["expected_sources"])

        top1 = int(top_k_accuracy(sources, expected, k=1))
        top3 = int(top_k_accuracy(sources, expected, k=3))
        recall = source_recall(sources, expected, k=3)
        relevance = binary_relevance(sources, expected)
        mrr_val = mrr(relevance[:3])
        ndcg_val = ndcg(relevance[:3])

        top1_correct += top1
        top3_correct += top3
        recall_sum += recall
        mrr_sum += mrr_val
        ndcg_sum += ndcg_val

        rows.append({
            "q": item["q"],
            "top1": bool(top1),
            "top3": bool(top3),
            "recall": recall,
            "mrr": mrr_val,
            "ndcg": ndcg_val,
            "sources": sources[:3],
            "score": scores[0] if scores else 0.0,
        })

    total = len(queries)
    return {
        "mode": mode,
        "top1": top1_correct / total,
        "top3": top3_correct / total,
        "source_recall": recall_sum / total,
        "mrr": mrr_sum / total,
        "ndcg@3": ndcg_sum / total,
        "rows": rows,
    }


def main():
    for mode in ["vector", "hybrid"]:
        result = evaluate(mode)
        print(f"\n{mode.upper()}")
        print(f"Top-1:            {result['top1']:.1%}")
        print(f"Top-3 query hit:  {result['top3']:.1%}")
        print(f"Source recall:    {result['source_recall']:.1%}")
        print(f"MRR:              {result['mrr']:.3f}")
        print(f"NDCG@3:           {result['ndcg@3']:.3f}")
        for row in result["rows"]:
            marker = "OK" if row["top1"] else "MISS"
            print(f"  [{marker}] {row['q']} -> {row['sources']}")


if __name__ == "__main__":
    main()
