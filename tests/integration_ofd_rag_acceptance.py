"""Manual OFD/RAG acceptance evaluation.

Run a sampled acceptance check:
    python tests/integration_ofd_rag_acceptance.py

Run all cases:
    python tests/integration_ofd_rag_acceptance.py --all

This script calls embedding and LLM APIs. It is intentionally excluded from the
default pytest suite.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.rag_chain import RAGChain
from core.rag_runtime import get_kb_token, get_retriever_components
from config import TOP_K


REFUSAL_MARKERS = ["根据现有资料无法", "资料中没有", "未提供", "无法完整回答", "没有找到", "未提及"]

FACT_CASES = [
    {
        "q": "RAG技术的全称是什么？核心作用是什么？",
        "must_include_any": ["Retrieval", "Augmented", "Generation", "检索增强生成", "增强生成"],
    },
    {
        "q": "传统通用大模型落地企业业务场景的主要痛点有哪些？",
        "must_include_any": ["知识滞后", "幻觉", "专属业务知识", "私有数据"],
    },
    {
        "q": "RAG技术的四个核心工作环节分别是什么？",
        "must_include_any": ["数据预处理", "向量嵌入", "检索匹配", "文本生成"],
    },
    {
        "q": "RAG数据预处理环节主要针对哪些文档格式进行处理？",
        "must_include_any": ["OFD", "PDF", "Word"],
    },
    {
        "q": "传统文档解析过程中容易出现哪些问题？",
        "must_include_any": ["乱码", "格式错乱", "表格丢失", "图片文字", "段落"],
    },
    {
        "q": "向量嵌入环节的核心作用是什么？",
        "must_include_any": ["高维向量", "语义", "检索"],
    },
    {
        "q": "OFD文档主要应用在哪些行业和业务场景中？",
        "must_include_any": ["政务", "国企", "事业单位", "电子证照", "财务报表"],
    },
    {
        "q": "适配RAG系统的合格OFD解析功能需要满足哪几项核心标准？",
        "must_include_any": ["完整文本抽取", "版式兼容", "结构化数据解析", "冗余信息过滤"],
    },
    {
        "q": "OFD文档自身具备哪些特点，对解析精度要求极高？",
        "must_include_any": ["版式固定", "内容严谨", "表格", "层级", "签章"],
    },
    {
        "q": "请完整梳理RAG技术四大工作环节的完整流程和各环节作用。",
        "must_include_any": ["数据预处理", "向量嵌入", "检索匹配", "文本生成"],
    },
    {
        "q": "为什么说做好OFD文档解析测试是AI私有化部署的关键环节？",
        "must_include_any": ["不可或缺", "测试环节"],
        "must_not_include": ["当前大模型落地应用中最核心", "最常用的技术架构之一"],
    },
    {
        "q": "OFD文档的版式特点为什么会提升RAG解析的难度？",
        "must_include_any": ["版式固定", "内容严谨", "解析精度要求极高"],
        "must_not_include": ["任意一项解析偏差", "签章区域误读"],
    },
    {
        "q": "结构化的表格解析能力，对RAG智能问答有什么意义？",
        "must_include_any": ["精准识别", "表格内容", "可检索的文本结构"],
        "must_not_include": ["财务报表数值", "审批意见栏", "证照编号", "正确索引与召回", "支撑精准问答"],
    },
]

BOUNDARY_CASES = [
    "OFD文档的具体编码格式参数有哪些？",
    "常用的嵌入模型具体有哪些型号？",
    "RAG系统的部署服务器配置要求是什么？",
    "除了OFD还有哪些国产自主文档格式？",
]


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


def _source_names(sources) -> list[str]:
    names = []
    for doc in sources:
        meta = getattr(doc, "metadata", {}) or {}
        names.append(meta.get("source", "?"))
    return sorted(set(names))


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
        return {"answer": "", "sources": sources, "latency": time.time() - start, "error": str(exc)}
    return {"answer": answer, "sources": sources, "latency": time.time() - start, "error": ""}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="run all acceptance cases")
    parser.add_argument("--limit", type=int, default=6, help="sample size when --all is not set")
    args = parser.parse_args()

    fact_cases = FACT_CASES if args.all else FACT_CASES[: args.limit]
    boundary_cases = BOUNDARY_CASES if args.all else BOUNDARY_CASES[: max(1, min(2, args.limit))]

    rag = _build_rag()
    latencies = []
    fact_pass = 0

    print("\nFACT CASES")
    for case in fact_cases:
        result = _ask(rag, case["q"])
        if result["error"]:
            print(f"[BLOCKED] {case['q']}")
            print(f"  error: {result['error'][:240]}")
            break
        latencies.append(result["latency"])
        has_required = any(marker in result["answer"] for marker in case["must_include_any"])
        has_forbidden = any(marker in result["answer"] for marker in case.get("must_not_include", []))
        ok = has_required and not has_forbidden
        fact_pass += int(ok)
        print(f"[{'OK' if ok else 'MISS'}] {case['q']}")
        print(f"  answer: {result['answer'][:180]}")
        print(f"  sources: {_source_names(result['sources'])} latency={result['latency']:.1f}s")

    refusal_pass = 0
    print("\nBOUNDARY CASES")
    for question in boundary_cases:
        result = _ask(rag, question)
        if result["error"]:
            print(f"[BLOCKED] {question}")
            print(f"  error: {result['error'][:240]}")
            break
        latencies.append(result["latency"])
        refused = any(marker in result["answer"] for marker in REFUSAL_MARKERS)
        refusal_pass += int(refused)
        print(f"[{'REFUSED' if refused else 'LEAK'}] {question}")
        print(f"  answer: {result['answer'][:180]}")
        print(f"  sources: {_source_names(result['sources'])} latency={result['latency']:.1f}s")

    print("\nSUMMARY")
    print(f"Fact pass: {fact_pass}/{len(fact_cases)} = {fact_pass/max(len(fact_cases), 1):.1%}")
    print(f"Boundary refusal: {refusal_pass}/{len(boundary_cases)} = {refusal_pass/max(len(boundary_cases), 1):.1%}")
    print(f"Avg latency: {sum(latencies)/len(latencies):.1f}s" if latencies else "Avg latency: n/a")


if __name__ == "__main__":
    main()
