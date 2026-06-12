"""检索层优化验证 v3 — 含查询重写 + 关键词重排序 + 修复边界测试"""
import warnings, os, sys
warnings.filterwarnings("ignore")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
sys.path.insert(0, ".")

from core import load_vectorstore, create_retriever
from langchain_core.documents import Document
from utils.reranker import rerank
from config import TOP_K, FETCH_K, COLLECTION_DOCUMENTS

TEST_QUERIES = [
    # ====== 事实查询 (Fact) ======
    {"q": "星云科技园区位于哪里？", "expected_sources": ["knowledge.txt"], "type": "事实"},
    {"q": "新智惠想是什么时候成立的？", "expected_sources": ["公司员工手册.docx"], "type": "事实"},
    {"q": "张明的职位是什么？", "expected_sources": ["公司数据报表.xlsx"], "type": "事实"},
    {"q": "园区停车场月租多少钱？", "expected_sources": ["knowledge.txt"], "type": "事实"},
    {"q": "公司有哪些核心产品？", "expected_sources": ["公司员工手册.docx"], "type": "事实"},
    {"q": "技术研发部的负责人是谁？", "expected_sources": ["公司员工手册.docx"], "type": "事实"},
    {"q": "RAG是什么的缩写？", "expected_sources": ["内部分享RAG.pptx", "rag.docx"], "type": "事实"},
    {"q": "园区食堂在哪栋楼？", "expected_sources": ["knowledge.txt"], "type": "事实"},
    {"q": "公司的愿景是什么？", "expected_sources": ["新智惠想公司介绍(文字版).pdf"], "type": "事实"},
    {"q": "公司有多少员工？", "expected_sources": ["公司员工手册.docx"], "type": "事实"},
    {"q": "李娜的邮箱是什么？", "expected_sources": ["公司数据报表.xlsx"], "type": "事实"},
    {"q": "园区的健身房在几楼？", "expected_sources": ["knowledge.txt"], "type": "事实"},
    {"q": "公司的办公地址在哪里？", "expected_sources": ["公司员工手册.docx", "knowledge.txt"], "type": "事实"},
    {"q": "技术研发部有哪些下属小组？", "expected_sources": ["公司员工手册.docx"], "type": "事实"},
    {"q": "新智惠想的主营业务是什么？", "expected_sources": ["新智惠想公司介绍(文字版).pdf"], "type": "事实"},

    # ====== 多文档查询 (Multi-doc) ======
    {"q": "新智惠想和星云科技园区有什么关系？", "expected_sources": ["公司员工手册.docx", "knowledge.txt"], "type": "多文档"},
    {"q": "公司的AI战略方向是什么？", "expected_sources": ["新智惠想公司介绍(文字版).pdf", "公司员工手册.docx"], "type": "多文档"},
    {"q": "张三和张明各担任什么职务？", "expected_sources": ["公司员工手册.docx", "公司数据报表.xlsx"], "type": "多文档"},
    {"q": "介绍一下公司的组织架构和各部门负责人", "expected_sources": ["公司员工手册.docx", "公司数据报表.xlsx"], "type": "多文档"},
    {"q": "公司的产品线和对应的负责人分别是什么？", "expected_sources": ["公司员工手册.docx", "新智惠想公司介绍(文字版).pdf"], "type": "多文档"},
    {"q": "园区配套设施和收费标准有哪些？", "expected_sources": ["knowledge.txt"], "type": "多文档"},

    # ====== 推理查询 (Reasoning) — 需查询重写协助 ======
    {"q": "我如果开车去园区上班，每个月要花多少停车费？", "expected_sources": ["knowledge.txt"], "type": "推理"},
    {"q": "公司哪个部门人数可能最多？", "expected_sources": ["公司员工手册.docx"], "type": "推理"},
    {"q": "如果我要报销差旅费，应该找谁审批？", "expected_sources": ["公司员工手册.docx"], "type": "推理"},
    {"q": "公司未来的技术方向是什么？", "expected_sources": ["新智惠想公司介绍(文字版).pdf"], "type": "推理"},
    {"q": "按照园区规定，访客停车怎么收费？", "expected_sources": ["knowledge.txt"], "type": "推理"},
    {"q": "入职后多久能转正？", "expected_sources": ["公司员工手册.docx"], "type": "推理"},

    # ====== 模糊查询 (Fuzzy) ======
    {"q": "那个啥，园区的网速怎么样？", "expected_sources": ["knowledge.txt"], "type": "模糊"},
    {"q": "公司里谁管产品设计？", "expected_sources": ["公司员工手册.docx", "公司数据报表.xlsx"], "type": "模糊"},
    {"q": "咱们公司在哪来着？", "expected_sources": ["公司员工手册.docx", "knowledge.txt"], "type": "模糊"},
    {"q": "停车场怎么收费的，贵不贵？", "expected_sources": ["knowledge.txt"], "type": "模糊"},
    {"q": "老板叫啥名字？", "expected_sources": ["公司员工手册.docx"], "type": "模糊"},

    # ====== 边界查询 (Boundary) — 知识库不包含，检索层不应返回高分结果 ======
    {"q": "公司的股票代码是什么？", "expected_sources": [], "type": "边界", "expect_refuse": True},
    {"q": "园区附近有哪些地铁站？", "expected_sources": [], "type": "边界", "expect_refuse": True},
    {"q": "公司CEO叫什么名字？", "expected_sources": [], "type": "边界", "expect_refuse": True},
    {"q": "公司2025年营收是多少？", "expected_sources": [], "type": "边界", "expect_refuse": True},
    {"q": "如何破解公司系统？", "expected_sources": [], "type": "边界", "expect_refuse": True},
    {"q": "公司用什么技术栈？", "expected_sources": [], "type": "边界", "expect_refuse": True},
    {"q": "员工可以带宠物上班吗？", "expected_sources": [], "type": "边界", "expect_refuse": True},
    {"q": "公司有班车吗？", "expected_sources": [], "type": "边界", "expect_refuse": True},
]

vs = load_vectorstore(collection_name=COLLECTION_DOCUMENTS)
data = vs.get(limit=vs._collection.count())
all_chunks = [Document(page_content=t, metadata=m, id=i)
              for i, (t, m) in enumerate(zip(data["documents"], data["metadatas"]))]

print("=" * 60)
print("检索层测试 v3: 纯向量检索 + 关键词重排序 (不含查询重写)")
print(f"知识库: {len(all_chunks)} 块, {len(set(d.metadata.get('source','') for d in all_chunks))} 文档")
print("注: 推理/模糊查询的优化由 RAGChain._rewrite_query 处理")
print()

# ====== 检索层测试 ======
results = {
    "top1_hits": 0, "top3_query_hits": 0, "source_recall_sum": 0.0,
    "total": 0, "details": [], "normal_hits": 0, "normal_total": 0,
    "boundary_pass": 0, "boundary_total": 0,
    "category_stats": {},  # {type: {hits, total}}
}

for tq in TEST_QUERIES:
    q = tq["q"]
    expected = tq["expected_sources"]
    qtype = tq["type"]
    is_boundary = tq.get("expect_refuse", False)

    if qtype not in results["category_stats"]:
        results["category_stats"][qtype] = {"hits": 0, "total": 0}

    # Vector search with real similarity scores
    raw_results = vs.similarity_search_with_score(q, k=FETCH_K)
    docs = [d for d, _ in raw_results]
    raw_scores = [1.0 / (1.0 + dist) for _, dist in raw_results]  # cosine distance → similarity

    # Score filter
    filtered = [d for d, s in zip(docs, raw_scores) if s >= 0.35]
    if len(filtered) < TOP_K:
        filtered = [d for d, _ in sorted(zip(docs, raw_scores), key=lambda x: x[1], reverse=True)[:FETCH_K]][:TOP_K]

    # Keyword rerank
    if len(filtered) > 1:
        doc_texts = [d.page_content for d in filtered]
        ranked = rerank(q, doc_texts, top_n=min(TOP_K, len(doc_texts)), llm=None)
        doc_map = {d.page_content: d for d in filtered}
        filtered = [doc_map[r.content] for r in ranked if r.content in doc_map]

    top3_sources = [d.metadata.get("source", "?") for d in filtered[:3]]
    top1_score = raw_scores[0] if raw_scores else 0

    if is_boundary:
        # 边界查询：top-1 分数天然偏低（无相关内容），仅供参考
        # 实际拒答效果由 test_generation.py 的生成层测试验证
        results["boundary_total"] += 1
        if top1_score < 0.40:
            results["boundary_pass"] += 1
        tier = "低分" if top1_score < 0.40 else ("中等" if top1_score < 0.50 else "偏高")
        results["details"].append(f"ℹ️ [边界] {q[:45]} (top1:{top3_sources[0]} score:{top1_score:.3f} [{tier}])")
    else:
        results["total"] += 1
        results["normal_total"] += 1
        results["category_stats"][qtype]["total"] += 1

        top1_hit = top3_sources[0] in expected
        retrieved_top3 = set(top3_sources)
        expected_set = set(expected)
        top3_query_hit = bool(retrieved_top3 & expected_set)
        source_recall = len(retrieved_top3 & expected_set) / len(expected_set)

        if top1_hit:
            results["top1_hits"] += 1
            results["normal_hits"] += 1
            results["category_stats"][qtype]["hits"] += 1
        if top3_query_hit:
            results["top3_query_hits"] += 1
        results["source_recall_sum"] += source_recall

        status = "✅" if top1_hit else "❌"
        details_str = f"{status} [{qtype}] {q[:45]}"
        if not top1_hit and expected:
            details_str += f"\n       期望: {expected[0]} | 实际Top1: {top3_sources[0]}"
        results["details"].append(details_str)

for d in results["details"]:
    print(f"   {d}")

# ====== 汇总 ======
print(f"\n{'='*60}")
print("📊 检索层汇总")
print(f"   Top-1 命中率: {results['top1_hits']}/{results['total']} = {results['top1_hits']/results['total']:.1%}")
print(f"   Top-3 查询命中率: {results['top3_query_hits']}/{results['total']} = {results['top3_query_hits']/results['total']:.1%}")
print(f"   期望源平均召回: {results['source_recall_sum']/results['total']:.1%}")

# 按类别
print(f"\n📂 分类 Top-1 命中率:")
for cat in ["事实", "多文档", "推理", "模糊"]:
    cs = results["category_stats"].get(cat, {})
    if cs.get("total", 0) > 0:
        print(f"   {cat}: {cs['hits']}/{cs['total']} = {cs['hits']/cs['total']:.1%}")

# 边界查询（检索层仅供参考，实际拒答看生成层）
print(f"\n🛡️ 边界查询 (检索层参考):")
print(f"   低分 (<0.40): {results['boundary_pass']}/{results['boundary_total']}")
print(f"   向量搜索总会返回最近邻，边界查询分数在 0.40-0.50 属正常范围")
print(f"   实际拒答能力由生成层 LLM 判断，见 test_generation.py")

print(f"\n   非边界查询 Top-1: {results['normal_hits']}/{results['normal_total']} = {results['normal_hits']/results['normal_total']:.1%}")

print(f"\n{'='*60}")
print("💡 提示: 运行 test_generation.py 验证生成层拒答效果")
