import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document

from config import CHROMA_PERSIST_DIR, FETCH_K
from core.ingest_service import _temporary_upload_path
from core.kb_manager import get_kb_stats, get_available_sources
from core.retriever import HybridRetriever
from utils.conversation_store import _clean_conv, _db_path as _conv_db_path, _path, load_all, save
from utils.task_store import _connect as _task_connect, _db_path as _task_db_path, create_task, get_task, list_tasks, mark_stale_tasks_failed, update_task


def _sqlite_rows():
    db_path = Path(CHROMA_PERSIST_DIR) / "chroma.sqlite3"
    assert db_path.exists(), "chroma.sqlite3 should exist for offline quality checks"
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            """
            SELECT doc.string_value AS document,
                   src.string_value AS source,
                   typ.string_value AS type
            FROM embeddings e
            LEFT JOIN embedding_metadata doc
                ON doc.id=e.id AND doc.key='chroma:document'
            LEFT JOIN embedding_metadata src
                ON src.id=e.id AND src.key='source'
            LEFT JOIN embedding_metadata typ
                ON typ.id=e.id AND typ.key='type'
            """
        ).fetchall()


def test_kb_metadata_quality():
    rows = _sqlite_rows()
    assert rows, "knowledge base should not be empty"

    docs = [(doc or "", src or "", typ or "") for doc, src, typ in rows]
    short_count = sum(1 for doc, _, _ in docs if len(doc.strip()) < 20)
    missing_source = sum(1 for _, source, _ in docs if not source)
    missing_type = sum(1 for _, _, typ in docs if not typ)
    duplicate_prefixes = Counter(doc[:120] for doc, _, _ in docs if doc)
    duplicate_excess = sum(count - 1 for count in duplicate_prefixes.values() if count > 1)

    assert missing_source == 0
    assert missing_type == 0
    assert duplicate_excess == 0
    assert short_count / len(docs) < 0.02


def test_kb_stats_match_sqlite_metadata():
    rows = _sqlite_rows()
    stats = get_kb_stats()
    sources = get_available_sources()

    source_counts = Counter(source for _, source, typ in rows if typ != ".faq")
    faq_rows = [row for row in rows if row[2] == ".faq"]

    assert stats["total_chunks"] == len(rows)
    assert stats["faq_count"] == len(faq_rows)
    assert sorted(sources) == sorted(source_counts)
    assert {item["name"]: item["chunks"] for item in stats["files"]} == dict(source_counts)


class _FakeCollection:
    name = "documents"


class _FakeVectorstore:
    def __init__(self, docs):
        self._collection = _FakeCollection()
        self.docs = docs
        self.last_k = None

    def similarity_search_with_score(self, query, k, filter=None):
        self.last_k = k
        return [(doc, 0.1) for doc in self.docs[:k]]


def test_hybrid_retriever_caps_vector_fetch():
    docs = [
        Document(page_content=f"测试文档 {i}", metadata={"source": "unit"})
        for i in range(200)
    ]
    fake_vs = _FakeVectorstore(docs)
    retriever = HybridRetriever(vectorstores=[fake_vs], chunks=docs, k=5, fetch_k=FETCH_K)

    retrieved, scores = retriever.retrieve("测试", k=5)

    assert fake_vs.last_k == FETCH_K
    assert len(retrieved) == 5
    assert len(scores) == 5


def test_hybrid_retriever_applies_source_filter_to_all_collections():
    docs = [Document(page_content="目标文档", metadata={"source": "selected.pdf"})]

    class FakeCollection:
        def __init__(self, name):
            self.name = name

    class FakeVectorstore:
        def __init__(self, name):
            self._collection = FakeCollection(name)
            self.filters = []

        def similarity_search_with_score(self, query, k, filter=None):
            self.filters.append(filter)
            return [(docs[0], 0.1)] if self._collection.name == "documents" else []

    selected_filter = {"source": {"$in": ["selected.pdf"]}}
    doc_vs = FakeVectorstore("documents")
    faq_vs = FakeVectorstore("faq")
    retriever = HybridRetriever(
        vectorstores=[doc_vs, faq_vs],
        chunks=docs,
        k=1,
        fetch_k=FETCH_K,
        where_filter=selected_filter,
    )

    retriever.retrieve("目标", k=1)

    assert doc_vs.filters == [selected_filter]
    assert faq_vs.filters == [selected_filter]


def test_hybrid_retriever_filters_query_stopwords_for_core_concepts():
    docs = [
        Document(
            page_content="序言 普通心理学 第六版 教材 内容 研究 心理学 历史",
            metadata={"source": "book.pdf"},
        ),
        Document(
            page_content="适应是我们熟悉的一种感觉现象，由刺激物持续作用引起感受性的变化。",
            metadata={"source": "book.pdf"},
        ),
        Document(
            page_content="智力量表包括言语量表和操作量表，用于测量个体能力。",
            metadata={"source": "book.pdf"},
        ),
    ]

    class FakeVectorstore:
        _collection = _FakeCollection()

        def similarity_search_with_score(self, query, k, filter=None):
            return [(doc, 10.0) for doc in docs]

    retriever = HybridRetriever(vectorstores=[FakeVectorstore()], chunks=docs, k=1, fetch_k=3)

    retrieved, _ = retriever.retrieve("根据《普通心理学》第六版，什么是感觉适应？", k=1)

    assert "适应是我们熟悉的一种感觉现象" in retrieved[0].page_content


def test_hybrid_retriever_prefers_chunks_covering_all_core_terms():
    docs = [
        Document(page_content="感觉系统的分类和感觉器官的适宜刺激。", metadata={"source": "book.pdf"}),
        Document(page_content="适应是由刺激物持续作用而引起的感受性的变化。", metadata={"source": "book.pdf"}),
        Document(page_content="视觉适应是一种感觉现象，会改变感受性。", metadata={"source": "book.pdf"}),
    ]

    class FakeVectorstore:
        _collection = _FakeCollection()

        def similarity_search_with_score(self, query, k, filter=None):
            return [(docs[0], 0.01), (docs[1], 0.01), (docs[2], 10.0)]

    retriever = HybridRetriever(vectorstores=[FakeVectorstore()], chunks=docs, k=1, fetch_k=3)

    retrieved, _ = retriever.retrieve("感觉适应", k=1)

    assert retrieved[0].page_content == "视觉适应是一种感觉现象，会改变感受性。"


def test_clean_ocr_text_removes_scanned_page_headers():
    from utils.text_processor import clean_ocr_text

    raw = "普通 102 心理学 人们利用它的规律。感第 101 IL 觉|章 暗适应是指视觉感受性提高。眼晴 國限"

    cleaned = clean_ocr_text(raw)

    assert "普通 102 心理学" not in cleaned
    assert "感第 101 IL 觉|章" not in cleaned
    assert "眼睛" in cleaned
    assert "阈限" in cleaned
    assert "暗适应是指视觉感受性提高" in cleaned


def test_precision_rank_prefers_definition_over_question_list(monkeypatch):
    from core.retrieval_pipeline import RetrievalPipeline

    docs = [
        Document(page_content="思考题 试说明暗适应与明适应的特点及其机制？", metadata={"source": "book.pdf"}),
        Document(page_content="视觉适应是由刺激物持续作用而引起的感受性的变化。", metadata={"source": "book.pdf"}),
    ]

    class FakeRetriever:
        pass

    monkeypatch.setattr("core.retrieval_pipeline.get_llm", lambda streaming=False: object())
    pipeline = RetrievalPipeline(FakeRetriever(), top_k=1)

    ranked_docs, ranked_scores = pipeline._precision_rank("感觉适应", docs, [1.0, 0.8])

    assert ranked_docs[0].page_content.startswith("视觉适应")
    assert ranked_scores[0] >= 0.8


def test_precision_score_penalizes_sensory_adaptation_tangent():
    from core.retrieval_pipeline import _precision_score

    tangent = "注意的动摇是感觉器官的局部适应使对物体的感受性交替而短暂地下降的现象。"
    core = "视觉适应是由刺激物持续作用而引起的感受性的变化，常见的有暗适应和明适应。"

    assert _precision_score("感觉适应", core) > _precision_score("感觉适应", tangent)
    assert _precision_score("感觉适应", tangent) < 0.75


def test_pipeline_inferred_source_scope_filters_cross_domain_noise(monkeypatch):
    from core.retrieval_pipeline import RetrievalPipeline

    docs = [
        Document(page_content="普通心理学中关于感觉和记忆的内容", metadata={"source": "普通心理学（第六版）.pdf"}),
        Document(page_content="财务部陈七负责差旅报销审批", metadata={"source": "公司员工手册.docx"}),
        Document(page_content="张明是技术研发部算法工程师", metadata={"source": "公司数据报表.xlsx"}),
    ]

    class FakeRetriever:
        pass

    monkeypatch.setattr("core.retrieval_pipeline.get_llm", lambda streaming=False: object())
    pipeline = RetrievalPipeline(FakeRetriever(), top_k=2)

    filtered, scores, scoped = pipeline._filter_by_inferred_source_scope(
        "如果我要报销差旅费，应该找谁审批？",
        docs,
        [1.0, 0.9, 0.8],
    )

    assert scoped is True
    assert [doc.metadata["source"] for doc in filtered] == ["公司员工手册.docx", "公司数据报表.xlsx"]


def test_pipeline_inferred_source_scope_keeps_psychology_domain(monkeypatch):
    from core.retrieval_pipeline import RetrievalPipeline

    docs = [
        Document(page_content="普通心理学中视觉适应的内容", metadata={"source": "普通心理学（第六版）.pdf"}),
        Document(page_content="公司员工手册内容", metadata={"source": "公司员工手册.docx"}),
    ]

    class FakeRetriever:
        pass

    monkeypatch.setattr("core.retrieval_pipeline.get_llm", lambda streaming=False: object())
    pipeline = RetrievalPipeline(FakeRetriever(), top_k=1)

    filtered, scores, scoped = pipeline._filter_by_inferred_source_scope(
        "什么是感觉适应？",
        docs,
        [0.8, 1.0],
    )

    assert scoped is True
    assert [doc.metadata["source"] for doc in filtered] == ["普通心理学（第六版）.pdf"]


def test_retriever_source_scope_for_expense_and_executive_queries():
    from core.retriever import _infer_allowed_source_keywords

    assert _infer_allowed_source_keywords("如果我要报销差旅费，应该找谁审批？") == (
        "公司员工手册",
        "公司数据报表",
    )
    assert _infer_allowed_source_keywords("老板叫啥名字？") == (
        "公司员工手册",
        "新智惠想公司介绍",
    )


def test_upload_temp_paths_are_unique_and_sanitized():
    first = _temporary_upload_path("../同名.txt", upload_dir="data")
    second = _temporary_upload_path("../同名.txt", upload_dir="data")

    assert first != second
    assert first.parent == Path("data")
    assert second.parent == Path("data")
    assert first.name.endswith("_同名.txt")
    assert ".." not in first.parts


def test_conversation_sources_are_serialized_safely():
    conv = {
        "id": "unit",
        "title": "测试",
        "messages": [
            {
                "role": "assistant",
                "content": "回答",
                "sources": [
                    Document(
                        page_content="片段内容",
                        metadata={"source": "knowledge.txt", "_score": 0.8},
                    ),
                    "legacy-source.txt",
                ],
            }
        ],
        "memory_dicts": [],
    }

    cleaned = _clean_conv(conv)
    sources = cleaned["messages"][0]["sources"]

    assert sources[0] == {"source": "knowledge.txt", "score": 0.8, "content": "片段内容"}
    assert sources[1] == {"source": "legacy-source.txt", "score": 0.0, "content": ""}


def test_conversation_ids_reject_path_segments():
    for conv_id in ["../escape", "nested/path", "bad:id", ""]:
        try:
            _path(conv_id)
        except KeyError:
            pass
        else:
            raise AssertionError(f"conversation id should be rejected: {conv_id}")


def test_task_store_round_trip():
    task = create_task("unit_task_1", filename="demo.txt", message="queued")
    assert task["status"] == "parsing"
    assert task["stage"] == "queued"
    assert task["progress"] == 0

    updated = update_task(
        "unit_task_1",
        status="done",
        stage="done",
        progress=100,
        chunks=3,
        message="ok",
    )
    loaded = get_task("unit_task_1")

    assert updated["chunks"] == 3
    assert loaded["status"] == "done"
    assert loaded["stage"] == "done"
    assert loaded["progress"] == 100
    assert loaded["message"] == "ok"
    assert _task_db_path().exists()
    assert any(item["id"] == "unit_task_1" for item in list_tasks(statuses=["done"]))


def test_stale_tasks_are_marked_failed():
    create_task("unit_stale_task", filename="stale.pdf", message="queued")
    with _task_connect() as conn:
        conn.execute(
            "UPDATE tasks SET updated_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00+00:00", "unit_stale_task"),
        )

    assert mark_stale_tasks_failed(stale_minutes=1440) >= 1
    task = get_task("unit_stale_task")

    assert task["status"] == "failed"
    assert task["stage"] == "failed"
    assert task["progress"] == 100


def test_document_task_endpoint_returns_progress_fields():
    from fastapi.testclient import TestClient
    from main import app

    create_task("unit_progress_endpoint", filename="demo.pdf", message="queued")
    update_task(
        "unit_progress_endpoint",
        stage="chunking",
        progress=45,
        chunks=12,
        message="正在切分",
    )

    client = TestClient(app)
    response = client.get("/api/documents/tasks/unit_progress_endpoint")

    assert response.status_code == 200
    payload = response.json()
    assert payload["stage"] == "chunking"
    assert payload["progress"] == 45
    assert payload["chunks"] == 12
    assert payload["message"]

    list_response = client.get("/api/documents/tasks?status=parsing")
    assert list_response.status_code == 200
    tasks = list_response.json()
    assert any(item["id"] == "unit_progress_endpoint" for item in tasks)
    update_task("unit_progress_endpoint", status="done", stage="done", progress=100, message="test task completed")


def test_task_ids_reject_path_segments():
    try:
        get_task("../escape")
    except KeyError:
        pass
    else:
        raise AssertionError("task id should be rejected")


def test_api_token_extraction():
    from starlette.requests import Request
    from main import _request_api_token

    request = Request({
        "type": "http",
        "method": "GET",
        "path": "/api/documents",
        "headers": [(b"authorization", b"Bearer secret-token")],
    })
    assert _request_api_token(request) == "secret-token"


def test_conversation_store_round_trip_sqlite():
    save({
        "id": "unit_sqlite_conv",
        "title": "SQLite 会话",
        "messages": [{"role": "user", "content": "hello"}],
        "memory_dicts": [],
    })

    all_convs = load_all()
    assert all_convs["unit_sqlite_conv"]["title"] == "SQLite 会话"
    assert all_convs["unit_sqlite_conv"]["messages"][0]["content"] == "hello"
    assert _conv_db_path().exists()


def test_upload_rejects_oversized_file(monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import app.api.documents as documents_api

    monkeypatch.setattr(documents_api, "MAX_UPLOAD_FILE_MB", 0)
    client = TestClient(app)
    response = client.post(
        "/api/documents/upload",
        files=[("files", ("too-big.txt", b"x", "text/plain"))],
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload[0]["status"] == "failed"
    assert "大小限制" in payload[0]["message"]


def test_document_background_ingest_is_sync_for_progress_polling():
    import inspect
    from app.api.documents import _ingest_file_background

    assert inspect.iscoroutinefunction(_ingest_file_background) is False


def test_settings_parse_and_validate_env_values():
    from pydantic import ValidationError
    from config import Settings

    settings = Settings(
        BACKEND="vllm",
        CORS_ALLOWED_ORIGINS="http://localhost:3000, https://example.com",
        MAX_UPLOAD_FILE_MB="12",
        TOP_K="8",
    )

    assert settings.backend == "vllm"
    assert settings.cors_allowed_origins == ["http://localhost:3000", "https://example.com"]
    assert settings.max_upload_file_mb == 12
    assert settings.top_k == 8

    try:
        Settings(TOP_K="0")
    except ValidationError:
        pass
    else:
        raise AssertionError("invalid TOP_K should fail validation")


def test_source_diverse_selection_caps_repeated_sources():
    from langchain_core.documents import Document
    from core.retriever import _select_source_diverse

    docs = [
        Document(page_content=f"a{i}", metadata={"source": "a"})
        for i in range(4)
    ] + [
        Document(page_content="b", metadata={"source": "b"}),
        Document(page_content="c", metadata={"source": "c"}),
    ]

    selected = _select_source_diverse(
        list(range(len(docs))),
        docs,
        k=4,
        max_per_source=2,
    )

    assert selected == [0, 1, 4, 5]


def test_backup_file_iterator_excludes_secrets_and_bytecode():
    from backup_state import _iter_backup_files

    rels = [rel.as_posix() for _, rel in _iter_backup_files(include_cache=True)]

    assert ".env" not in rels
    assert not any("__pycache__" in rel for rel in rels)
    assert not any(rel.endswith(".pyc") for rel in rels)


def test_retriever_runtime_cache_keys_include_top_k(monkeypatch):
    import core.rag_runtime as runtime

    calls = []

    class FakeCollection:
        name = "documents"

        def count(self):
            return 0

    class FakeVectorstore:
        _collection = FakeCollection()

    def fake_load_all_collections():
        return [FakeVectorstore()]

    def fake_create_retriever(vss, chunks, mode, top_k, fetch_k, where_filter):
        calls.append(top_k)
        return {"top_k": top_k}

    monkeypatch.setattr("core.kb_manager._load_all_collections", fake_load_all_collections)
    monkeypatch.setattr("core.retriever.create_retriever", fake_create_retriever)
    runtime.clear_runtime_cache()

    runtime.get_retriever_components((1, 1), "hybrid", (), 3)
    runtime.get_retriever_components((1, 1), "hybrid", (), 3)
    runtime.get_retriever_components((1, 1), "hybrid", (), 8)

    assert calls == [3, 8]
    runtime.clear_runtime_cache()


def test_retrieval_pipeline_expands_model_function_queries():
    from core.retrieval_pipeline import RetrievalPipeline

    query = RetrievalPipeline._augment_query("工作记忆模型")

    assert "视觉空间模板" in query
    assert "中央执行系统" in query
    assert "情景缓冲器" in query
    assert "各自功能" in query


def test_retrieval_pipeline_adds_adjacent_chunks(monkeypatch):
    from core.retrieval_pipeline import RetrievalPipeline

    chunks = [
        Document(page_content="前一段", metadata={"source": "a.pdf"}),
        Document(page_content="命中段", metadata={"source": "a.pdf", "_score": 0.9}),
        Document(page_content="后一段功能说明", metadata={"source": "a.pdf"}),
        Document(page_content="其他文档", metadata={"source": "b.pdf"}),
    ]

    class FakeRetriever:
        pass

    retriever = FakeRetriever()
    retriever.chunks = chunks
    monkeypatch.setattr("core.retrieval_pipeline.get_llm", lambda streaming=False: object())

    pipeline = RetrievalPipeline(retriever, top_k=5)
    expanded = pipeline._expand_adjacent_chunks([chunks[1]])

    assert [doc.page_content for doc in expanded] == ["前一段", "命中段", "后一段功能说明"]


def test_retrieval_pipeline_merges_adjacent_context_without_extra_sources(monkeypatch):
    from core.retrieval_pipeline import RetrievalPipeline

    chunks = [
        Document(page_content="更前一段", metadata={"source": "a.pdf"}),
        Document(page_content="前一段", metadata={"source": "a.pdf"}),
        Document(page_content="命中段", metadata={"source": "a.pdf", "_score": 0.9}),
        Document(page_content="后一段功能说明", metadata={"source": "a.pdf"}),
        Document(page_content="更后一段", metadata={"source": "a.pdf"}),
    ]

    class FakeRetriever:
        pass

    retriever = FakeRetriever()
    retriever.chunks = chunks
    monkeypatch.setattr("core.retrieval_pipeline.get_llm", lambda streaming=False: object())

    pipeline = RetrievalPipeline(retriever, top_k=1)
    merged, count = pipeline._merge_adjacent_context([chunks[2]])

    assert count == 1
    assert len(merged) == 1
    assert merged[0].page_content.startswith("命中段")
    assert "前一段" in merged[0].page_content
    assert "后一段功能说明" in merged[0].page_content
    assert "更前一段" in merged[0].page_content
    assert "更后一段" in merged[0].page_content


def test_retrieval_pipeline_filters_zero_lexical_overlap():
    from core.retrieval_pipeline import RetrievalPipeline

    docs = [
        Document(page_content="工作记忆模型包括语音环路。", metadata={"source": "a.pdf"}),
        Document(page_content="unrelated english reference memory", metadata={"source": "b.pdf"}),
    ]

    kept = RetrievalPipeline._filter_by_lexical_overlap("工作记忆模型 语音环路", docs)

    assert kept == [docs[0]]


def test_retrieval_pipeline_backfills_to_top_k(monkeypatch):
    from core.retrieval_pipeline import RetrievalPipeline

    docs = [
        Document(page_content="a", metadata={"source": "s"}),
        Document(page_content="b", metadata={"source": "s"}),
        Document(page_content="c", metadata={"source": "s"}),
    ]

    class FakeRetriever:
        pass

    monkeypatch.setattr("core.retrieval_pipeline.get_llm", lambda streaming=False: object())
    pipeline = RetrievalPipeline(FakeRetriever(), top_k=3)

    filled = pipeline._backfill_to_top_k([docs[0]], docs)

    assert [doc.page_content for doc in filled] == ["a", "b", "c"]


def test_rerank_disabled_skips_api_reranker(monkeypatch):
    import utils.reranker as reranker

    called = False

    def fake_api(query, documents):
        nonlocal called
        called = True
        return [("bad", 1.0)]

    monkeypatch.setattr(reranker, "_api_rerank_score", fake_api)
    ranked = reranker.rerank("问题", ["无关A", "无关B"], use_cross_encoder=False, llm=None)

    assert called is False
    assert len(ranked) == 2


def test_dashscope_rerank_response_parser():
    from utils.reranker import _parse_rerank_results

    documents = ["文档 A", "文档 B", "文档 C"]
    payload = {
        "output": {
            "results": [
                {"index": 1, "relevance_score": 0.91},
                {"index": 2, "relevance_score": 0.44},
            ]
        }
    }

    scored = _parse_rerank_results(payload, documents)

    assert scored is not None
    assert scored[0] == ("文档 B", 0.91)
    assert scored[1] == ("文档 C", 0.44)
    assert ("文档 A", 0.22) in scored


def test_trim_keeps_docs_when_all_rerank_scores_zero():
    from core.retrieval_pipeline import RetrievalPipeline

    docs = [
        Document(page_content="a", metadata={}),
        Document(page_content="b", metadata={}),
        Document(page_content="c", metadata={}),
    ]
    kept_docs, kept_scores = RetrievalPipeline._trim_reranked_docs("问题", docs, [0.0, 0.0, 0.0])

    assert kept_docs == docs
    assert kept_scores == [0.0, 0.0, 0.0]


def test_pipeline_skips_reranker_when_rerank_disabled(monkeypatch):
    from core import retrieval_pipeline as pipeline_mod
    from core.retrieval_pipeline import RetrievalPipeline

    docs = [
        Document(page_content="relevant", metadata={"source": "a", "_score": 0.9}),
        Document(page_content="irrelevant", metadata={"source": "a", "_score": 0.1}),
    ]

    class FakeRetriever:
        def retrieve(self, query, k):
            return docs, [0.9, 0.1]

    monkeypatch.setattr("core.retrieval_pipeline.get_llm", lambda streaming=False: object())

    def fail_rerank(*args, **kwargs):
        raise AssertionError("rerank should not be called when disabled")

    monkeypatch.setattr(pipeline_mod, "rerank", fail_rerank)

    pipeline = RetrievalPipeline(FakeRetriever(), mode="hybrid", use_rerank=False, top_k=1)
    result_docs = []
    for item in pipeline.run("模型功能"):
        if isinstance(item, tuple) and item[0] == "__docs__":
            result_docs = item[1]

    assert result_docs[0].page_content == "relevant"


def test_prompt_templates_load_for_all_ui_options():
    from app.core.prompt_loader import get_prompt_text

    for name in ["default", "casual", "legal", "academic", "psychology_tutor"]:
        text = get_prompt_text(name)
        assert "{context}" in text
        assert "{question}" in text

    default = get_prompt_text("default")
    casual = get_prompt_text("casual")
    psychology = get_prompt_text("psychology_tutor")
    assert "不使用「简单来说」" in default
    assert "回答开头必须用「简单来说：」" in casual
    assert "不使用 ### 标题" in casual
    assert "提出背景—核心成分—运行机制—关键证据—易混区分" in psychology


def test_session_memory_resets_when_chat_settings_change(monkeypatch):
    import app.api.chat as chat_api

    class FakeRag:
        def __init__(self):
            self.reset_called = False
            self.memory = None

        def reset_memory(self):
            self.reset_called = True

        def set_memory_dicts(self, dicts):
            self.memory = dicts

    rag = FakeRag()
    monkeypatch.setattr(chat_api, "load_all", None, raising=False)

    def fake_load_all():
        return {
            "s1": {
                "messages": [
                    {"role": "assistant", "content": "old", "settings": {"prompt_name": "default"}}
                ],
                "memory_dicts": [{"type": "human", "data": {"content": "old"}}],
            }
        }

    monkeypatch.setattr("utils.conversation_store.load_all", fake_load_all)
    chat_api._restore_session_memory(rag, "s1", {"prompt_name": "casual"})

    assert rag.reset_called is True
    assert rag.memory is None


def test_rag_engine_passes_mode_prompt_topk_and_temperature(monkeypatch):
    from app.core.rag_engine import RAGEngine

    captured = []

    class FakeRag:
        def ask(self, question):
            return {"answer": f"ok:{question}", "sources": []}

        def ask_stream(self, question):
            yield "stream"
            yield ("__sources__", [])

    def fake_get_or_build(self, **kwargs):
        captured.append(kwargs)
        return FakeRag()

    monkeypatch.setattr(RAGEngine, "_get_or_build_rag", fake_get_or_build)
    engine = RAGEngine()

    engine.ask_sync(
        "q1",
        mode="vector",
        top_k=3,
        temperature=0.7,
        prompt_name="legal",
        detail_level="detailed",
        use_rerank=False,
        use_expansion=True,
        use_rewrite=False,
    )
    list(engine.ask_stream(
        "q2",
        mode="hybrid",
        top_k=9,
        temperature=0.2,
        prompt_name="academic",
        detail_level="concise",
        use_rerank=True,
        use_expansion=False,
        use_rewrite=True,
    ))

    assert captured[0]["mode"] == "vector"
    assert captured[0]["top_k"] == 3
    assert captured[0]["temperature"] == 0.7
    assert captured[0]["prompt_name"] == "legal"
    assert captured[0]["detail_level"] == "detailed"
    assert captured[0]["use_rerank"] is False
    assert captured[0]["use_expansion"] is True
    assert captured[0]["use_rewrite"] is False

    assert captured[1]["mode"] == "hybrid"
    assert captured[1]["top_k"] == 9
    assert captured[1]["temperature"] == 0.2
    assert captured[1]["prompt_name"] == "academic"
    assert captured[1]["detail_level"] == "concise"


def test_rag_engine_sync_returns_hallucination_report(monkeypatch):
    from app.core.rag_engine import RAGEngine
    import app.core.rag_engine as rag_engine_mod

    docs = [Document(page_content="source text", metadata={"source": "a.txt"})]

    class FakeRag:
        def ask(self, question):
            return {"answer": "answer sentence。", "sources": docs}

    monkeypatch.setattr(RAGEngine, "_get_or_build_rag", lambda self, **kwargs: FakeRag())
    monkeypatch.setattr(
        rag_engine_mod,
        "_run_hallucination_check",
        lambda answer, source_docs, enabled: [
            {"sentence": "answer sentence。", "supported": True, "confidence": 0.9, "best_match": "source text"}
        ] if enabled else None,
    )

    result = RAGEngine().ask_sync("q", use_hallucination_check=True)

    assert result["hallucination_report"][0]["supported"] is True
    assert result["sources"][0]["document"] == "a.txt"


def test_rag_engine_sync_decomposes_when_enabled(monkeypatch):
    from app.core.rag_engine import RAGEngine
    import app.core.rag_engine as rag_engine_mod
    import app.core.decomposer as decomposer

    asked = []

    class FakeRag:
        def ask(self, question):
            asked.append(question)
            return {
                "answer": f"answer:{question}",
                "sources": [Document(page_content=f"doc:{question}", metadata={"source": "a.txt"})],
            }

    monkeypatch.setattr(RAGEngine, "_get_or_build_rag", lambda self, **kwargs: FakeRag())
    monkeypatch.setattr(rag_engine_mod, "_should_decompose", lambda question: True)
    monkeypatch.setattr(decomposer, "decompose_query", lambda question, llm: ["sub1", "sub2"])
    monkeypatch.setattr(decomposer, "aggregate_sub_answers", lambda original, subs, llm: "combined")
    monkeypatch.setattr("utils.llm_client.get_llm", lambda temperature=0.0: object())

    result = RAGEngine().ask_sync("compare", use_decompose=True)

    assert asked == ["sub1", "sub2"]
    assert result["answer"] == "combined"
    assert len(result["sources"]) == 2


def test_rag_engine_stream_done_includes_hallucination_report(monkeypatch):
    from app.core.rag_engine import RAGEngine
    import app.core.rag_engine as rag_engine_mod

    docs = [Document(page_content="source text", metadata={"source": "a.txt"})]

    class FakeRag:
        def ask_stream(self, question):
            yield ("__sources__", docs)
            yield "answer sentence。"

    monkeypatch.setattr(RAGEngine, "_get_or_build_rag", lambda self, **kwargs: FakeRag())
    monkeypatch.setattr(
        rag_engine_mod,
        "_run_hallucination_check",
        lambda answer, source_docs, enabled: [
            {"sentence": "answer sentence。", "supported": False, "confidence": 0.1, "best_match": None}
        ] if enabled else None,
    )

    events = list(RAGEngine().ask_stream("q", use_hallucination_check=True, use_decompose=False))
    done = next(data for event, data in events if event == "done")

    assert done["hallucination_report"][0]["supported"] is False


def test_source_excerpt_prefers_function_details():
    from app.core.rag_engine import _source_excerpt

    text = "开头说明" * 60 + "视觉空间模板用于存储和加工视觉与空间的信息。" + "后续说明" * 80
    excerpt = _source_excerpt(text, max_chars=120)

    assert excerpt.startswith("...")
    assert "视觉空间模板用于存储和加工视觉与空间的信息" in excerpt


def test_chat_request_validates_controls():
    from pydantic import ValidationError
    from app.models.chat import ChatRequest

    req = ChatRequest(
        question="hello",
        retrieval_mode="vector",
        top_k=20,
        temperature=1.0,
        prompt_name="casual",
        detail_level="detailed",
    )
    assert req.retrieval_mode.value == "vector"
    assert req.top_k == 20
    assert req.temperature == 1.0
    assert req.detail_level == "detailed"

    invalid_cases = [
        {"retrieval_mode": "bad"},
        {"top_k": 0},
        {"top_k": 21},
        {"temperature": -0.1},
        {"temperature": 1.1},
        {"prompt_name": "../default"},
        {"detail_level": "verbose"},
    ]
    for patch in invalid_cases:
        try:
            ChatRequest(question="hello", **patch)
        except ValidationError:
            pass
        else:
            raise AssertionError(f"invalid ChatRequest should fail: {patch}")


def test_stream_route_forwards_chat_controls(monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import app.api.chat as chat_api

    captured = {}

    class FakeRag:
        def set_memory_dicts(self, dicts):
            pass

        def reset_memory(self):
            pass

        def get_memory_dicts(self):
            return []

        def ask_stream(self, **kwargs):
            captured.update(kwargs)
            yield ("token", "ok")
            yield ("sources", [])
            yield ("done", {"answer": "ok", "status": "answered"})

    monkeypatch.setattr(chat_api, "get_rag", lambda: FakeRag())

    client = TestClient(app)
    with client.stream(
        "POST",
        "/api/chat/unit_forward/stream",
        json={
            "question": "hello",
            "retrieval_mode": "vector",
            "top_k": 4,
            "temperature": 0.6,
            "prompt_name": "academic",
            "detail_level": "detailed",
            "use_rerank": False,
            "use_expansion": True,
            "use_rewrite": False,
            "use_decompose": False,
            "use_hallucination_check": True,
            "source_filter": ["knowledge.txt"],
        },
    ) as response:
        assert response.status_code == 200
        list(response.iter_text())

    assert captured["mode"] == "vector"
    assert captured["top_k"] == 4
    assert captured["temperature"] == 0.6
    assert captured["prompt_name"] == "academic"
    assert captured["detail_level"] == "detailed"
    assert captured["use_rerank"] is False
    assert captured["use_expansion"] is True
    assert captured["use_rewrite"] is False
    assert captured["use_decompose"] is False
    assert captured["use_hallucination_check"] is True
    assert captured["source_filter"] == ["knowledge.txt"]


def test_static_chat_controls_are_wired_to_request_body():
    html = Path("static/index.html").read_text(encoding="utf-8")

    required_control_ids = [
        "retrievalMode",
        "promptName",
        "detailLevel",
        "topK",
        "temperature",
        "useRerank",
        "useRewrite",
        "useExpansion",
        "useDecompose",
        "useHallucination",
        "sourceFilter",
    ]
    for control_id in required_control_ids:
        assert f'id="{control_id}"' in html

    required_request_fields = [
        "retrieval_mode: settings.retrieval_mode",
        "top_k: settings.top_k",
        "use_rerank: settings.use_rerank",
        "use_rewrite: settings.use_rewrite",
        "use_expansion: settings.use_expansion",
        "use_decompose: settings.use_decompose",
        "use_hallucination_check: settings.use_hallucination_check",
        "prompt_name: settings.prompt_name",
        "detail_level: settings.detail_level",
        "temperature: settings.temperature",
        "source_filter: settings.source_filter",
    ]
    for field in required_request_fields:
        assert field in html

    assert "currentDataLines.join('\\n')" in html
    assert "flushSSEEvent" in html
    assert "renderHallucinationReport" in html
    assert "hallucination_report" in html
    assert "doc-main-pane" in html
    assert "doc-preview-pane" in html
    assert "doc-preview-body" in html
    assert "clearDocumentPreview" in html
    assert "restoreUploadTasks" in html
    assert "isRestorableUploadTask" in html
    assert "/api/documents/tasks?status=parsing&status=pending" in html
    assert "uploadPollToken" in html
    assert "renderUploadProgress" in html
    assert "progress" in html
    assert "处理中 ${pendingCount}" in html
    assert "getSelectedSources()" in html
    assert "localStorage.setItem('source_filter'" in html
    assert 'input type="checkbox" value="${escapeAttr(src)}"' in html
    assert 'value="psychology_tutor"' in html

    sidebar_pos = html.index('class="sidebar"')
    conv_pos = html.index('id="convSection"')
    rightbar_pos = html.index('class="rightbar"')
    assert sidebar_pos < conv_pos < rightbar_pos


def test_rag_chain_streams_sources_before_tokens(monkeypatch):
    from core.rag_chain import RAGChain

    docs = [Document(page_content="工作记忆模型包括语音环路。", metadata={"source": "a.pdf"})]

    class FakePipeline:
        use_expansion = False

        def run(self, question):
            yield ("__status__", "retrieved")
            yield ("__docs__", docs)

    class FakeStreamLLM:
        def stream(self, messages):
            class Chunk:
                content = "answer"

            yield Chunk()

    class FakeMemory:
        def load_memory_variables(self, inputs):
            return {"chat_history": []}

        def save_context(self, inputs, outputs):
            pass

    class FakePrompt:
        def format(self, **kwargs):
            return kwargs["question"]

    chain = object.__new__(RAGChain)
    chain.mode = "hybrid"
    chain._pipeline = FakePipeline()
    chain.memory = FakeMemory()
    chain._qa_prompt = FakePrompt()
    chain.llm_stream = FakeStreamLLM()

    events = list(chain.ask_stream("工作记忆模型"))
    source_idx = next(i for i, item in enumerate(events) if isinstance(item, tuple) and item[0] == "__sources__")
    token_idx = next(i for i, item in enumerate(events) if item == "answer")

    assert source_idx < token_idx


def test_kb_management_endpoints(monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import app.api.kb as kb_api

    monkeypatch.setattr("core.kb_manager.get_available_sources", lambda: ["a.txt"])
    monkeypatch.setattr("core.kb_manager.get_document_preview", lambda filename: "preview" if filename == "a.txt" else None)
    monkeypatch.setattr("core.kb_manager.list_faq_entries", lambda: [{"faq_id": "f1", "question": "q"}])
    monkeypatch.setattr("core.kb_manager.add_faq_entry", lambda question, answer: "newfaq")
    monkeypatch.setattr("core.kb_manager.delete_faq_entry", lambda faq_id: 1 if faq_id == "f1" else 0)
    monkeypatch.setattr("core.kb_manager.clear_knowledge_base", lambda: 7)
    monkeypatch.setattr("core.rag_runtime.clear_runtime_cache", lambda: None)

    client = TestClient(app)

    assert client.get("/api/documents/sources").json() == ["a.txt"]
    assert client.get("/api/documents/preview/a.txt").json()["preview"] == "preview"
    assert client.get("/api/faq").json()[0]["faq_id"] == "f1"
    assert client.post("/api/faq", json={"question": "q", "answer": "a"}).json()["faq_id"] == "newfaq"
    assert client.delete("/api/faq/f1").json()["chunks_removed"] == 1
    assert client.delete("/api/knowledge-base").json()["cleared_chunks"] == 7
    prompts = client.get("/api/prompts").json()
    assert any(p["name"] == "default" for p in prompts)
