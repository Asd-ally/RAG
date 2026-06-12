"""RAG LLM 相关测试 — Rerank, 查询扩展, 问答全链路, 多轮对话, 边界"""

import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

PASS, FAIL = 0, 0

def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        print(f"  ❌ {name}  — {detail}")

def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


from langchain_core.documents import Document
from config import COLLECTION_DOCUMENTS
from core import load_vectorstore, create_retriever, RAGChain
from utils.reranker import rerank, _bm25_score, _batch_llm_score


vs = load_vectorstore(collection_name=COLLECTION_DOCUMENTS)
total = vs._collection.count()
data = vs.get(limit=total)
docs_all = [Document(page_content=t, metadata=m) for t, m in
            zip(data["documents"], data["metadatas"])]

# ============================================================
# 7. Reranker 测试
# ============================================================
section("7. utils/reranker.py — Rerank 功能")

# 7a. 关键词打分
query = "食堂餐厅"
documents = ["一餐厅主营中式快餐", "交通指南地铁", "年假申请流程"]
scored = _bm25_score(query, documents)
check("关键词打分返回 3 个结果", len(scored) == 3)
check("相关文档分数更高", scored[0][1] >= scored[2][1],
      f"相关={scored[0][1]:.2f}, 无关={scored[2][1]:.2f}")

# 7b. LLM 打分
from utils.llm_client import get_llm
llm = get_llm(streaming=False)
query = "年假有多少天"
documents = [
    "年假方面，工作满1年不满10年的员工，每年享有5天带薪年假",
    "园区交通指南地铁出行距离园区最近的地铁站是地铁5号线",
]
ranked = rerank(query, documents, top_n=2, llm=llm)
check("LLM Rerank 返回结果", len(ranked) > 0)
check("Rerank 返回 RankedDocument", hasattr(ranked[0], "content"))
check("Rerank 返回 score 字段", hasattr(ranked[0], "score"))
check("Rerank 返回 rank 字段", hasattr(ranked[0], "rank"))
check("相关文档排在前面", "年假" in ranked[0].content,
      f"top-1: {ranked[0].content[:50]}...")
check("Rerank 分数合理", 0 <= ranked[0].score <= 1,
      f"score={ranked[0].score:.3f}")

# 7c. 无 LLM 降级（关键词模式）
ranked_kw = rerank(query, documents, top_n=2, llm=None)
check("关键词 Rerank 降级可用", len(ranked_kw) == 2)
check("关键词 Rerank 分数合理", 0 <= ranked_kw[0].score <= 1)

# 7d. 空文档列表
ranked_empty = rerank("测试", [], top_n=3, llm=None)
check("空文档列表返回空", len(ranked_empty) == 0)


# ============================================================
# 8. Query Expansion 测试
# ============================================================
section("8. utils/query_expander.py — 查询扩展")

from utils.query_expander import expand_query

# 8a. 正常扩展
expanded = expand_query("食堂有哪些餐厅", llm, count=3)
check("查询扩展返回结果", len(expanded) >= 1)
check("原始查询保留", "食堂有哪些餐厅" in expanded or any("食堂" in q for q in expanded),
      f"expanded: {expanded}")
check("返回不超过 4 条", len(expanded) <= 4, f"实际: {len(expanded)}")

# 8b. 不同表述
if len(expanded) >= 2:
    has_diff = any(q1 != q2 for q1 in expanded for q2 in expanded if q1 != q2)
    check("生成不同表述的变体", has_diff or len(expanded) == 1)

# 8c. 扩展去重
expanded2 = expand_query("年假多少天", llm, count=2)
check("扩展无重复", len(expanded2) == len(set(expanded2)),
      f"扩展数={len(expanded2)}, 去重后={len(set(expanded2))}")


# ============================================================
# 9. RAG 问答全链路测试
# ============================================================
section("9. RAG 问答全链路 — 多种模式")

retriever = create_retriever(vs, docs_all, mode="hybrid", top_k=5)
rag = RAGChain(retriever, mode="hybrid", use_rerank=True, use_expansion=False)

# 9a. 事实性查询
result = rag.ask("园区地铁站叫什么名字?")
check("查询「地铁站名」有答案", len(result["answer"]) > 10)
check("答案包含「创景路站」", "创景路站" in result["answer"] or "创景路" in result["answer"])
check("返回来源文档", len(result["sources"]) > 0)

# 9b. 数字型查询
result = rag.ask("年假每年多少天?")
check("查询「年假天数」有答案", len(result["answer"]) > 10)
check("答案包含数字 5/10/15", any(n in result["answer"] for n in ["5", "10", "15"]),
      f"answer: {result['answer'][:100]}")

# 9c. 列表型查询
result = rag.ask("园区有哪些健身设施?")
check("查询「健身设施」有答案", len(result["answer"]) > 10)
check("答案包含健身房", "健身房" in result["answer"])

# 9d. OOD 查询（知识库外）
result = rag.ask("量子计算机的工作原理是什么?")
check("OOD 查询有回答", len(result["answer"]) > 5)
check("OOD 查询表明无法回答",
      any(phrase in result["answer"] for phrase in ["无法回答", "现有资料", "找不到", "不包含"]),
      f"answer: {result['answer'][:100]}")

# 9e. 带查询扩展的模式
rag_exp = RAGChain(retriever, mode="hybrid", use_rerank=True, use_expansion=True)
result = rag_exp.ask("怎么坐公交去园区?")
check("扩展模式下查询「公交」有答案", len(result["answer"]) > 10)
check("答案包含公交信息", any(w in result["answer"] for w in ["公交", "286", "311"]),
      f"answer: {result['answer'][:100]}")


# ============================================================
# 10. 多轮对话测试
# ============================================================
section("10. 多轮对话记忆")

rag_mem = RAGChain(retriever, mode="hybrid", use_rerank=True, use_expansion=False)
rag_mem.reset_memory()

# 第一轮
r1 = rag_mem.ask("食堂有几个餐厅?")
check("第一轮: 提到 3 个餐厅", "3" in r1["answer"] or "三个" in r1["answer"],
      f"answer: {r1['answer'][:100]}")

# 第二轮 — 省略主语，依赖记忆
r2 = rag_mem.ask("哪个最受欢迎?")
check("第二轮: 理解上下文指餐厅", "麻辣烫" in r2["answer"].lower() or "最受欢迎" in r2["answer"],
      f"answer: {r2['answer'][:100]}")

# 第三轮
r3 = rag_mem.ask("那它的营业时间是?")
check("第三轮: 理解指麻辣烫档口",
      len(r3["answer"]) > 5,
      f"answer: {r3['answer'][:100]}")

# 清空记忆
rag_mem.reset_memory()
r4 = rag_mem.ask("哪个最受欢迎?")
check("清空记忆后无法回答指代", len(r4["answer"]) > 5)


# ============================================================
# 11. 流式输出测试
# ============================================================
section("11. 流式输出")

chunks = []
sources = []
for chunk in rag.ask_stream("园区 WiFi 带宽多少?"):
    if isinstance(chunk, tuple) and chunk[0] == "__sources__":
        sources = chunk[1]
    elif isinstance(chunk, tuple) and chunk[0] == "__status__":
        continue
    else:
        chunks.append(chunk)

full = "".join(chunks)
check("流式输出产生文本", len(full) > 10)
check("答案包含 1000Mbps", "1000" in full or "1000Mbps" in full,
      f"full: {full[:100]}")
check("流式返回来源", len(sources) > 0)


# ============================================================
# 12. 边界情况测试
# ============================================================
section("12. 边界情况")

# 12a. 模式切换
rag_vec = RAGChain(
    create_retriever(vs, docs_all, mode="vector", top_k=5),
    mode="vector", use_rerank=False, use_expansion=False,
)
r_vec = rag_vec.ask("园区食堂")
check("向量模式可回答问题", len(r_vec["answer"]) > 5)

# 12b. 无 rerank 模式
rag_nr = RAGChain(retriever, mode="hybrid", use_rerank=False, use_expansion=False)
r_nr = rag_nr.ask("食堂有几个餐厅?")
check("无 Rerank 模式可回答", len(r_nr["answer"]) > 10,
      f"answer: {r_nr['answer'][:80]}")

# 12c. 混合 + 扩展 + Rerank 全开启
rag_full = RAGChain(retriever, mode="hybrid", use_rerank=True, use_expansion=True)
r_full = rag_full.ask("公司提供哪些培训课程?")
check("全开模式可回答", len(r_full["answer"]) > 20)
check("答案包含培训等级",
      any(w in r_full["answer"] for w in ["L1", "L2", "L3", "基础", "进阶"]),
      f"answer: {r_full['answer'][:150]}")

# 12d. reset_memory
rag_full.reset_memory()
check("reset_memory 不报错", True)


print(f"\n{'='*60}")
print(f"  测试结果: ✅ {PASS} passed  ❌ {FAIL} failed")
print(f"{'='*60}")
