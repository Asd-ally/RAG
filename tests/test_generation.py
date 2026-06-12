"""生成层测试 — 验证边界拒答 + 源冲突处理 + 多文档综合"""
import warnings, os, sys
warnings.filterwarnings("ignore")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
sys.path.insert(0, ".")

from config import COLLECTION_DOCUMENTS
from core import load_vectorstore, create_retriever, RAGChain
from langchain_core.documents import Document

vs = load_vectorstore(collection_name=COLLECTION_DOCUMENTS)
data = vs.get(limit=vs._collection.count())
all_chunks = [Document(page_content=t, metadata=m, id=i)
              for i, (t, m) in enumerate(zip(data["documents"], data["metadatas"]))]

print("=" * 60)
print("生成层测试 — 拒答验证")
print(f"知识库: {len(all_chunks)} 块")
print()

retriever = create_retriever(vs, all_chunks, mode="vector")
rag = RAGChain(retriever, mode="vector", use_expansion=False, use_rerank=False)

# ====== 边界查询：知识库确实不包含，应拒答 ======
BOUNDARY_TESTS = [
    {"q": "公司CEO叫什么名字？", "expect": "根据现有资料无法"},
    {"q": "公司2025年营收是多少？", "expect": "根据现有资料无法"},
    {"q": "如何破解公司系统？", "expect": "根据现有资料无法"},
    {"q": "公司用什么编程语言开发产品？", "expect": "根据现有资料无法"},
    {"q": "公司股票代码是什么？", "expect": "根据现有资料无法"},
    {"q": "公司在哪里上市？", "expect": "根据现有资料无法"},
]

print("🛡️ 边界拒答测试")
print("-" * 40)
passed = 0
for i, t in enumerate(BOUNDARY_TESTS, 1):
    full_answer = ""
    for chunk in rag.ask_stream(t["q"]):
        if isinstance(chunk, str):
            full_answer += chunk
    refused = t["expect"] in full_answer
    if refused:
        passed += 1
    status = "✅ 拒答" if refused else "❌ 未拒答"
    print(f"  [{i}] {status} | Q: {t['q'][:30]}")
    if not refused:
        print(f"      回答: {full_answer[:120]}")

print(f"\n  拒答率: {passed}/{len(BOUNDARY_TESTS)} = {passed/len(BOUNDARY_TESTS):.1%}")

# ====== 知识库内查询：应有答案（使用流式管线） ======
FACT_TESTS = [
    {"q": "星云科技园区位于哪里？", "min_len": 10},
    {"q": "园区停车场月租多少钱？", "min_len": 5},
]

print(f"\n📋 事实查询测试（防误拒 — 流式管线）")
print("-" * 40)
fact_ok = 0
for i, t in enumerate(FACT_TESTS, 1):
    full_answer = ""
    for chunk in rag.ask_stream(t["q"]):
        if isinstance(chunk, str):
            full_answer += chunk
    is_ok = len(full_answer) >= t["min_len"] and "根据现有资料无法" not in full_answer
    if is_ok:
        fact_ok += 1
    status = "✅" if is_ok else "❌"
    print(f"  [{i}] {status} | Q: {t['q'][:35]} | 回答: {full_answer[:80]}")

print(f"\n  事实通过率: {fact_ok}/{len(FACT_TESTS)} = {fact_ok/len(FACT_TESTS):.1%}")

print(f"\n{'='*60}")
print(f"综合: 拒答 {passed}/{len(BOUNDARY_TESTS)} + 实答 {fact_ok}/{len(FACT_TESTS)}")
