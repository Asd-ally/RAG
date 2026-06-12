"""Manual generation-layer RAG evaluation with MRR / NDCG.

Run explicitly:
    python tests/integration_generation_eval.py

Loads eval queries from tests/eval_queries.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import TOP_K
from core.rag_chain import RAGChain
from core.rag_runtime import get_kb_token, get_retriever_components
from tests.eval_metrics import binary_relevance, mrr, ndcg

EVAL_FILE = Path(__file__).resolve().parent / "eval_queries.json"

with open(EVAL_FILE, encoding="utf-8") as f:
    _eval_data = json.load(f)

FACT_TESTS = _eval_data["generation_fact"]
BOUNDARY_TESTS = [item["q"] for item in _eval_data["boundary"]]
REFUSAL_MARKERS = _eval_data["refusal_markers"]


def _build_rag():
    vss, retriever, where_filter = get_retriever_components(get_kb_token(), "hybrid", tuple(), TOP_K)
    return RAGChain(
        retriever,
        mode="hybrid",
        use_expansion=False,
        where_filter=where_filter,
        use_rerank=False,
        use_rewrite=False,
        vectorstores=vss,
    )


def _ask(rag: RAGChain, question: str):
    answer = ""
    sources = []
    start = time.time()
    try:
        for chunk in rag.ask_stream(question):
            if isinstance(chunk, tuple) and chunk[0] == "__sources__":
                sources = chunk[1]
            elif isinstance(chunk, str):
                answer += chunk
    except Exception as exc:
        return {
            "answer": "",
            "sources": sources,
            "latency": time.time() - start,
            "error": str(exc),
        }
    return {
        "answer": answer,
        "sources": sources,
        "latency": time.time() - start,
        "error": "",
    }


def main():
    rag = _build_rag()

    fact_pass = 0
    source_pass = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    latencies = []

    print("\nFACT TESTS")
    for item in FACT_TESTS:
        result = _ask(rag, item["q"])
        if result["error"]:
            print(f"[BLOCKED] {item['q']}")
            print(f"  error: {result['error'][:240]}")
            break
        latencies.append(result["latency"])
        source_names = {doc.metadata.get("source", "?") for doc in result["sources"]}
        has_answer = any(marker in result["answer"] for marker in item["must_include_any"])
        has_source = bool(source_names & set(item["expected_sources"]))

        source_list = [doc.metadata.get("source", "?") for doc in result["sources"]]
        relevance = binary_relevance(source_list, set(item["expected_sources"]))
        mrr_val = mrr(relevance[:3])
        ndcg_val = ndcg(relevance[:3])
        mrr_sum += mrr_val
        ndcg_sum += ndcg_val

        fact_pass += int(has_answer)
        source_pass += int(has_source)
        print(f"[{'OK' if has_answer else 'MISS'}] {item['q']}")
        print(f"  answer: {result['answer'][:180]}")
        print(f"  sources: {sorted(source_names)} MRR={mrr_val:.3f} NDCG@3={ndcg_val:.3f} latency={result['latency']:.1f}s")

    refusal_pass = 0
    print("\nBOUNDARY TESTS")
    for question in BOUNDARY_TESTS:
        result = _ask(rag, question)
        if result["error"]:
            print(f"[BLOCKED] {question}")
            print(f"  error: {result['error'][:240]}")
            break
        latencies.append(result["latency"])
        refused = any(marker in result["answer"] for marker in REFUSAL_MARKERS)
        refusal_pass += int(refused)
        source_names = {doc.metadata.get("source", "?") for doc in result["sources"]}
        print(f"[{'REFUSED' if refused else 'LEAK'}] {question}")
        print(f"  answer: {result['answer'][:180]}")
        print(f"  sources: {sorted(source_names)} latency={result['latency']:.1f}s")

    print("\nSUMMARY")
    print(f"Fact answer pass:  {fact_pass}/{len(FACT_TESTS)} = {fact_pass/len(FACT_TESTS):.1%}")
    print(f"Fact source pass:  {source_pass}/{len(FACT_TESTS)} = {source_pass/len(FACT_TESTS):.1%}")
    print(f"MRR:               {mrr_sum/max(len(FACT_TESTS), 1):.3f}")
    print(f"NDCG@3:            {ndcg_sum/max(len(FACT_TESTS), 1):.3f}")
    print(f"Boundary refusal:  {refusal_pass}/{len(BOUNDARY_TESTS)} = {refusal_pass/max(len(BOUNDARY_TESTS), 1):.1%}")
    if latencies:
        print(f"Avg latency:       {sum(latencies)/len(latencies):.1f}s")
    else:
        print("Avg latency: n/a")


if __name__ == "__main__":
    main()
