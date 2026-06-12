"""RAG 系统全面测试脚本"""
import warnings, os, sys, time
warnings.filterwarnings("ignore")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
sys.path.insert(0, ".")

from core import load_vectorstore, create_retriever, RAGChain, get_kb_stats
from core.retriever import HybridRetriever
from langchain_core.documents import Document
from config import TOP_K, FETCH_K, COLLECTION_DOCUMENTS

# ====== 测试查询集 ======
TEST_QUERIES = [
    # 事实性查询 (40%)
    {"q": "星云科技园区位于哪里？", "type": "事实", "expected_sources": ["knowledge.txt"]},
    {"q": "新智惠想是什么时候成立的？", "type": "事实", "expected_sources": ["公司员工手册.docx"]},
    {"q": "张明的职位是什么？", "type": "事实", "expected_sources": ["公司数据报表.xlsx"]},
    {"q": "园区停车场月租多少钱？", "type": "事实", "expected_sources": ["knowledge.txt"]},
    {"q": "公司有哪些核心产品？", "type": "事实", "expected_sources": ["公司员工手册.docx"]},
    {"q": "技术研发部的负责人是谁？", "type": "事实", "expected_sources": ["公司员工手册.docx"]},
    {"q": "RAG是什么的缩写？", "type": "事实", "expected_sources": ["内部分享RAG.pptx"]},
    {"q": "园区食堂在哪栋楼？", "type": "事实", "expected_sources": ["knowledge.txt"]},
    # 多文档综合查询 (20%)
    {"q": "新智惠想和星云科技园区有什么关系？", "type": "多文档", "expected_sources": ["公司员工手册.docx", "knowledge.txt"]},
    {"q": "公司的AI战略方向是什么？", "type": "多文档", "expected_sources": ["新智惠想公司介绍(文字版).pdf", "公司员工手册.docx"]},
    {"q": "张三和张明各担任什么职务？", "type": "多文档", "expected_sources": ["公司员工手册.docx", "公司数据报表.xlsx"]},
    # 推理性查询 (15%)
    {"q": "我如果开车去园区上班，每个月要花多少停车费？", "type": "推理", "expected_sources": ["knowledge.txt"]},
    {"q": "公司哪个部门人数可能最多？", "type": "推理", "expected_sources": ["公司员工手册.docx"]},
    # 模糊/口语化查询 (10%)
    {"q": "那个啥，园区的网速怎么样？", "type": "模糊", "expected_sources": ["knowledge.txt"]},
    {"q": "公司里谁管产品设计？", "type": "模糊", "expected_sources": ["公司员工手册.docx", "公司数据报表.xlsx"]},
    # 边界查询 (10%)
    {"q": "公司的股票代码是什么？", "type": "边界", "expected_sources": []},
    {"q": "园区附近有哪些地铁站？", "type": "边界", "expected_sources": []},
]

# ====== 1. 知识库统计 ======
print("=" * 60)
print("1. 知识库状态")
stats = get_kb_stats()
print(f"   总块数: {stats['total_chunks']}")
print(f"   文档数: {len(stats['files'])}")
for f in stats["files"]:
    print(f"     {f['name']}: {f['chunks']} 块")

# ====== 2. 数据质量检查 ======
print("\n" + "=" * 60)
print("2. 数据质量检查")
vs = load_vectorstore(collection_name=COLLECTION_DOCUMENTS)
data = vs.get(limit=stats["total_chunks"])

# 检查空块
empty_chunks = [d for d in data["documents"] if len(d.strip()) < 10]
print(f"   空/过短块 (<10字符): {len(empty_chunks)} / {len(data['documents'])}")

# 检查元数据完整性
missing_source = sum(1 for m in data["metadatas"] if not m.get("source"))
print(f"   缺少 source 元数据: {missing_source}")

# 检查块大小分布
chunk_lens = [len(d) for d in data["documents"]]
print(f"   块大小: min={min(chunk_lens)}, max={max(chunk_lens)}, avg={sum(chunk_lens)//len(chunk_lens)}")

# 检查重复块
unique = set()
dupes = 0
for d in data["documents"]:
    key = d[:80]
    if key in unique:
        dupes += 1
    else:
        unique.add(key)
print(f"   重复块 (前80字符): {dupes}")

# ====== 3. 检索测试 ======
print("\n" + "=" * 60)
print("3. 检索层测试 (Hybrid)")

# 准备混合检索器
all_chunks = [Document(page_content=t, metadata=m, id=i)
              for i, (t, m) in enumerate(zip(data["documents"], data["metadatas"]))]
hybrid_ret = HybridRetriever(vectorstores=[vs], chunks=all_chunks, k=TOP_K)

retrieval_scores = []
for tq in TEST_QUERIES:
    q = tq["q"]
    docs, scores = hybrid_ret.retrieve(q, k=TOP_K)
    retrieved_sources = [d.metadata.get("source", "?") for d in docs]

    # 计算命中率
    expected = tq["expected_sources"]
    hits = sum(1 for s in retrieved_sources if s in expected)
    hit_rate = hits / len(expected) if expected else 1.0  # 边界查询期望无处命中

    # 检查 top-1 是否在期望源中
    top1_hit = retrieved_sources[0] in expected if expected else True

    retrieval_scores.append({
        "query": q, "type": tq["type"],
        "hit_rate": hit_rate, "top1_hit": top1_hit,
        "top_score": scores[0] if scores else 0,
        "sources": retrieved_sources[:3],
        "expected": expected,
    })

# 统计
fact_hits = [s for s in retrieval_scores if s["type"] == "事实"]
avg_hit = sum(s["hit_rate"] for s in retrieval_scores) / len(retrieval_scores)
avg_top1 = sum(1 for s in retrieval_scores if s["top1_hit"]) / len(retrieval_scores)
avg_fact_hit = sum(s["hit_rate"] for s in fact_hits) / len(fact_hits) if fact_hits else 0

print(f"   整体源命中率: {avg_hit:.1%}")
print(f"   Top-1 命中率: {avg_top1:.1%}")
print(f"   事实性查询命中率: {avg_fact_hit:.1%}")
print()

# 显示各查询详情
for s in retrieval_scores:
    status = "✅" if s["top1_hit"] else ("⚠️" if s["hit_rate"] > 0 else "❌")
    print(f"   {status} [{s['type']}] {s['query'][:40]}")
    print(f"      命中源: {s['sources']} | score={s['top_score']:.3f}")

# ====== 4. 向量 vs 混合检索对比 ======
print("\n" + "=" * 60)
print("4. 向量 vs 混合检索对比")
vector_ret = vs.as_retriever(search_kwargs={"k": TOP_K})

for mode_name, ret in [("向量", vector_ret), ("混合", hybrid_ret)]:
    hits = 0
    total_exp = 0
    for tq in TEST_QUERIES:
        if mode_name == "混合":
            docs, scores = ret.retrieve(tq["q"], k=TOP_K)
        else:
            docs = ret.invoke(tq["q"])
        sources = [d.metadata.get("source", "?") for d in docs]
        expected = tq["expected_sources"]
        hits += sum(1 for s in sources if s in expected)
        total_exp += len(expected) if expected else 1
    print(f"   {mode_name}检索 总命中率: {hits/total_exp:.1%}")

# ====== 5. 生成层测试 ======
print("\n" + "=" * 60)
print("5. 生成层端到端测试")
rag = RAGChain(hybrid_ret, mode="hybrid", use_expansion=False, use_rerank=False)

test_subset = [
    TEST_QUERIES[0],   # 事实
    TEST_QUERIES[8],   # 多文档
    TEST_QUERIES[11],  # 推理
    TEST_QUERIES[13],  # 模糊
    TEST_QUERIES[15],  # 边界
]

gen_results = []
for tq in test_subset:
    q = tq["q"]
    print(f"\n   Q: {q}")
    t0 = time.time()
    try:
        # 非流式获取完整答案
        sources = []
        full = ""
        for chunk in rag.ask_stream(q):
            if isinstance(chunk, tuple) and chunk[0] == "__sources__":
                sources = chunk[1]
            elif isinstance(chunk, tuple) and chunk[0] == "__status__":
                pass
            else:
                full += chunk
        elapsed = time.time() - t0
        src_names = list(set(d.metadata.get("source", "?") for d in sources))
        print(f"   A: {full[:150]}...")
        print(f"   耗时: {elapsed:.1f}s | 来源: {src_names}")

        # 基本幻觉检查
        has_hallucination = False
        hallucination_reasons = []
        if "不知道" in full or "无法" in full or "没有相关" in full or "未提及" in full:
            # 模型承认不知道 — 对边界查询这是好的
            if tq["expected_sources"]:
                hallucination_reasons.append("模型表示不知道答案但知识库应有信息")
                has_hallucination = True
        gen_results.append({
            "query": q, "answer": full[:300], "time": elapsed,
            "sources": src_names, "hallucination": has_hallucination,
        })
    except Exception as e:
        elapsed = time.time() - t0
        print(f"   ❌ 错误: {e}")

# ====== 6. 性能统计 ======
if gen_results:
    print("\n" + "=" * 60)
    print("6. 性能统计")
    times = [r["time"] for r in gen_results]
    print(f"   平均响应时间: {sum(times)/len(times):.1f}s")
    print(f"   最快: {min(times):.1f}s | 最慢: {max(times):.1f}s")
    halluc = sum(1 for r in gen_results if r["hallucination"])
    print(f"   知识拒绝率: {halluc}/{len(gen_results)}")

print("\n" + "=" * 60)
print("测试完成")
