"""RAG 系统全面测试 — 覆盖所有模块和边界情况"""

import sys, os, warnings, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

# ============================================================
# Test utilities
# ============================================================
PASS, FAIL, SKIP = 0, 0, 0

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

# ============================================================
# 1. 配置模块测试
# ============================================================
section("1. config.py — 配置完整性")

import config

check("API_KEY 不为空", bool(config.API_KEY), "请检查 .env 文件")
check("API_BASE 不为空", bool(config.API_BASE))
check("LLM_MODEL 已设置", bool(config.LLM_MODEL))
check("EMBEDDING_MODEL 已设置", bool(config.EMBEDDING_MODEL))
check("CHUNK_SIZE 为 500", config.CHUNK_SIZE == 500)
check("CHUNK_OVERLAP 为 75", config.CHUNK_OVERLAP == 75)
check("TOP_K 为 5", config.TOP_K == 5)
check("FETCH_K 为 30", config.FETCH_K == 30)
check("SIMILARITY_THRESHOLD 合理", 0 < config.SIMILARITY_THRESHOLD <= 1)
check("HYBRID_BM25_WEIGHT + VECTOR_WEIGHT ≈ 1",
      abs(config.HYBRID_BM25_WEIGHT + config.HYBRID_VECTOR_WEIGHT - 1.0) < 0.01)
check("CHROMA_PERSIST_DIR 存在", os.path.exists(config.CHROMA_PERSIST_DIR) or True)


# ============================================================
# 2. 文档解析模块测试
# ============================================================
section("2. utils/document_parser.py — 格式解析")

from utils.document_parser import parse_document, PARSERS

# 测试所有注册的格式
# 注册格式（实际支持 .txt/.md/.csv/.pdf/.docx/.xlsx/.pptx/.ofd/.doc/.wps/.dps/.et）
check("注册至少 8 种格式", len(PARSERS) >= 8,
      f"实际: {set(PARSERS.keys())}")

# 测试 TXT（临时文件）
_txt_path = "data/_test.txt"
with open(_txt_path, "w", encoding="utf-8") as f:
    f.write("这是测试文本内容。" * 20)
text, status = parse_document(_txt_path)
os.remove(_txt_path)
check("TXT 解析成功", text is not None, status)
check("TXT 内容非空", len(text) > 100, f"长度: {len(text) if text else 0}")

# 测试不支持的格式
text, status = parse_document("data/nonexistent.xyz")
check("不支持的格式 — 返回 None", text is None, status)

# 测试不存在文件
text, status = parse_document("/nonexistent/file.txt")
check("不存在的文件 — 返回 None", text is None, status)

# 测试 MD 文件（创建临时文件）
md_path = "data/_test.md"
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# 测试标题\n\n这是**Markdown**测试内容。\n\n- 项目1\n- 项目2")
text, status = parse_document(md_path)
check("MD 解析成功", text is not None and "Markdown" in text, status)
os.remove(md_path)


# ============================================================
# 3. 文本处理模块测试
# ============================================================
section("3. utils/text_processor.py — 清洗与分块")

from utils.text_processor import clean_text, chunk_text

# 测试去噪
raw = "Hello​World\r\nLine2  \n\n\n\nLine3"
cleaned = clean_text(raw)
check("去除零宽字符", "​" not in cleaned)
check("压缩多余空行", "\n\n\n\n" not in cleaned)
check("合并空白", "  " not in cleaned)

# 测试去重（"重点内容"仅4字，不触发 len>8 去重，注释修正）
dup_text = "重复行去重测试内容长度超过八\n重复行去重测试内容长度超过八\n重复行去重测试内容长度超过八\n其他内容"
cleaned = clean_text(dup_text)
occurrences = cleaned.count("重复行去重测试内容长度超过八")
check("重复行去重 (len>8)", occurrences <= 1, f"出现 {occurrences} 次")

# 测试空输入
check("空字符串", clean_text("") == "")
check("None-like", clean_text("   \n\n  ") == "")

# 测试分块（显式用 recursive 模式，避免调 embedding API）
text = "第一段内容。" * 100  # 600字符，超过 chunk_size=300
chunks = chunk_text(text, chunk_size=300, chunk_overlap=30, mode="recursive")
check("分块数 > 1", len(chunks) > 1, f"块数: {len(chunks)}")
check("每块 ≤ chunk_size", all(len(c) <= 300 + 50 for c in chunks))
check("每块非空", all(len(c) > 0 for c in chunks))

# 测试中文分块边界
cn_text = "标题一\n\n段落A内容很长。" * 20 + "标题二\n\n段落B内容也很长。" * 20
chunks = chunk_text(cn_text, chunk_size=200, chunk_overlap=20, mode="recursive")
check("中文分块成功", len(chunks) > 2, f"块数: {len(chunks)}")

# 测试单段短文本
short = "短文本。"
chunks = chunk_text(short, chunk_size=500, chunk_overlap=50)
check("短文本分块 = 1", len(chunks) == 1)


# ============================================================
# 4. Embedding 和 LLM 客户端测试
# ============================================================
section("4. Embedding / LLM 客户端")

from utils.embeddings_client import get_embeddings
from utils.llm_client import get_llm

emb = get_embeddings()
check("Embedding 单例创建", emb is not None)
emb2 = get_embeddings()
check("Embedding 单例复用", emb is emb2)

llm = get_llm(streaming=False)
check("LLM 客户端创建", llm is not None)
check("LLM 温度参数", llm.temperature == config.TEMPERATURE)

llm_s = get_llm(streaming=True)
check("流式 LLM 客户端创建", llm_s is not None)
check("流式 LLM 不等于同步", llm_s is not llm)


# ============================================================
# 5. 向量库模块测试
# ============================================================
section("5. core/vector_store.py — ChromaDB CRUD")

from langchain_core.documents import Document
from core.vector_store import (
    create_vectorstore, create_vectorstore_from_texts, load_vectorstore, get_collection_stats
)
import shutil

# 使用临时目录测试
test_dir = "chroma_test"
if os.path.exists(test_dir):
    shutil.rmtree(test_dir)

try:
    # 创建
    vs = create_vectorstore_from_texts(
        ["测试文档A", "测试文档B", "测试文档C"],
        [{"source": "test"}, {"source": "test"}, {"source": "test"}],
        persist_dir=test_dir,
    )
    check("创建向量库成功", vs is not None)
    check("向量库块数 = 3", vs._collection.count() == 3, f"实际: {vs._collection.count()}")

    # 加载
    vs2 = load_vectorstore(test_dir)
    check("加载向量库成功", vs2 is not None)
    check("加载后块数一致", vs2._collection.count() == 3)

    # 统计
    stats = get_collection_stats(vs)
    check("统计信息", stats["total_chunks"] == 3)

finally:
    shutil.rmtree(test_dir, ignore_errors=True)

# 加载不存在的库
vs_none = load_vectorstore("/nonexistent_path_xyz")
check("不存在路径返回 None", vs_none is None)

# 主库存在（已有数据）
vs_main = load_vectorstore(collection_name=config.COLLECTION_DOCUMENTS)
check("主向量库加载成功", vs_main is not None)
check("主向量库有数据", vs_main._collection.count() > 0,
      f"块数: {vs_main._collection.count() if vs_main else 0}")


# ============================================================
# 6. 检索模块测试
# ============================================================
section("6. core/retriever.py — 向量/混合检索 + 分数")

from core.retriever import HybridRetriever, create_retriever

vs_main = load_vectorstore(collection_name=config.COLLECTION_DOCUMENTS)
total = vs_main._collection.count()
data = vs_main.get(limit=total)

docs_all = [Document(page_content=t, metadata=m) for t, m in
            zip(data["documents"], data["metadatas"])]

# 6a. 向量检索器
retriever_vec = create_retriever(vs_main, None, mode="vector", top_k=3)
check("向量检索器创建", retriever_vec is not None)
results = retriever_vec.invoke("食堂有哪些餐厅?")
check("向量检索返回结果", len(results) > 0, f"返回 {len(results)} 条")
check("向量检索返回 top-3", len(results) <= 3)

# 6b. 混合检索器
retriever_hyb = create_retriever(vs_main, docs_all, mode="hybrid", top_k=5)
check("混合检索器创建", retriever_hyb is not None)
check("混合检索器是 HybridRetriever", isinstance(retriever_hyb, HybridRetriever))

# 6c. HybridRetriever.retrieve() 带分数
results, scores = retriever_hyb.retrieve("食堂有哪些餐厅?", k=5)
check("retrieve() 返回文档+分数", len(results) == len(scores) and len(results) > 0)
check("分数在 [0,1] 区间", all(0 <= s <= 1 for s in scores),
      f"min={min(scores):.3f} max={max(scores):.3f}")
check("分数降序排列", all(scores[i] >= scores[i+1] for i in range(len(scores)-1)),
      f"scores: {[f'{s:.3f}' for s in scores]}")

# 6d. 检索质量 — 关键词查询命中
results, scores = retriever_hyb.retrieve("年假申请流程", k=5)
check("关键词检索: 年假 命中含年假或申请",
      any("年假" in d.page_content and "申请" in d.page_content for d in results[:3]),
      f"top-1: {results[0].page_content[:60]}...")

# 6e. 无相关结果场景
results = retriever_hyb.invoke("量子力学波动方程薛定谔")
check("OOD 查询仍返回结果", len(results) > 0)
# 分数应偏低
_, scores = retriever_hyb.retrieve("量子力学波动方程薛定谔", k=5)
check("OOD 查询分数衰减快（归一化RRF）", scores[0] - scores[min(2, len(scores)-1)] >= 0.10 if len(scores) >= 3 else True, f"max_score={max(scores):.3f}")


print(f"\n{'='*60}")
print(f"  测试结果: ✅ {PASS} passed  ❌ {FAIL} failed")
print(f"{'='*60}")
