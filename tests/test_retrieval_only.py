"""检索层优化验证"""
import warnings, os, sys
warnings.filterwarnings("ignore")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
sys.path.insert(0, ".")

from core import load_vectorstore, create_retriever
from langchain_core.documents import Document
from config import TOP_K, FETCH_K, COLLECTION_DOCUMENTS

TEST_QUERIES = [
    {"q": "星云科技园区位于哪里？", "expected_sources": ["knowledge.txt"]},
    {"q": "新智惠想是什么时候成立的？", "expected_sources": ["公司员工手册.docx"]},
    {"q": "张明的职位是什么？", "expected_sources": ["公司数据报表.xlsx"]},
    {"q": "园区停车场月租多少钱？", "expected_sources": ["knowledge.txt"]},
    {"q": "公司有哪些核心产品？", "expected_sources": ["公司员工手册.docx"]},
    {"q": "技术研发部的负责人是谁？", "expected_sources": ["公司员工手册.docx"]},
    {"q": "RAG是什么的缩写？", "expected_sources": ["内部分享RAG.pptx", "rag.docx"]},
    {"q": "园区食堂在哪栋楼？", "expected_sources": ["knowledge.txt"]},
    {"q": "新智惠想和星云科技园区有什么关系？", "expected_sources": ["公司员工手册.docx", "knowledge.txt"]},
    {"q": "公司的AI战略方向是什么？", "expected_sources": ["新智惠想公司介绍(文字版).pdf", "公司员工手册.docx"]},
    {"q": "我如果开车去园区上班，每个月要花多少停车费？", "expected_sources": ["knowledge.txt"]},
    {"q": "那个啥，园区的网速怎么样？", "expected_sources": ["knowledge.txt"]},
    {"q": "公司里谁管产品设计？", "expected_sources": ["公司员工手册.docx", "公司数据报表.xlsx"]},
]

vs = load_vectorstore(collection_name=COLLECTION_DOCUMENTS)
data = vs.get(limit=vs._collection.count())
all_chunks = [Document(page_content=t, metadata=m, id=i)
              for i, (t, m) in enumerate(zip(data["documents"], data["metadatas"]))]

print("=" * 60)
print("检索优化验证 (新配置: BM25=0.25, Vector=0.75, Threshold=0.35)")

for mode in ["vector", "hybrid"]:
    ret = create_retriever(vs, all_chunks, mode=mode, top_k=TOP_K)
    top1_hits = 0
    top3_query_hits = 0
    source_recall_sum = 0.0
    total = 0
    scores = []

    for tq in TEST_QUERIES:
        if mode == "hybrid":
            docs, s = ret.retrieve(tq["q"], k=TOP_K)
        else:
            docs = ret.invoke(tq["q"])
            s = [doc.metadata.get("_score", 0.5) for doc in docs]

        retrieved_sources = [d.metadata.get("source", "?") for d in docs]
        expected = tq["expected_sources"]
        top1_hit = retrieved_sources[0] in expected
        if top1_hit:
            top1_hits += 1
        retrieved_top3 = set(retrieved_sources[:3])
        expected_set = set(expected)
        if retrieved_top3 & expected_set:
            top3_query_hits += 1
        source_recall_sum += len(retrieved_top3 & expected_set) / len(expected_set)
        total += 1
        scores.append(s[0] if s else 0)

    print(f"\n{mode.upper()} 模式:")
    print(f"  Top-1 命中率: {top1_hits}/{total} = {top1_hits/total:.1%}")
    print(f"  Top-3 查询命中率: {top3_query_hits}/{total} = {top3_query_hits/total:.1%}")
    print(f"  期望源平均召回: {source_recall_sum/total:.1%}")
    print(f"  平均首分: {sum(scores)/len(scores):.3f}")
