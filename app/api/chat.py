"""对话 API 路由"""

from __future__ import annotations

import json
import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from app.api.deps import get_rag
from app.models.chat import (
    ChainType,
    ChatRequest,
    ChatResponse,
    HallucinationReport,
    RetrievalMode,
    SourceInfo,
    StreamEvent,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


# ---------------------------------------------------------------------------
# POST /api/chat — 单轮问答
# ---------------------------------------------------------------------------

@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """单轮问答（无会话上下文）"""
    rag = get_rag()

    try:
        result = rag.ask_sync(
            question=req.question,
            mode=req.retrieval_mode.value,
            use_rerank=req.use_rerank,
            use_expansion=req.use_expansion,
            use_rewrite=req.use_rewrite,
            use_decompose=req.use_decompose,
            use_hallucination_check=req.use_hallucination_check,
            top_k=req.top_k,
            source_filter=req.source_filter,
            temperature=req.temperature,
            prompt_name=req.prompt_name,
            detail_level=req.detail_level,
        )
    except Exception as exc:
        logger.exception("chat error: %s", exc)
        raise HTTPException(status_code=500, detail=f"问答失败: {exc}")

    return ChatResponse(
        answer=result["answer"],
        status=result["status"],
        sources=[SourceInfo(**s) for s in result.get("sources", [])],
        hallucination_report=[
            HallucinationReport(**item)
            for item in result.get("hallucination_report") or []
        ] if result.get("hallucination_report") is not None else None,
        processing_time_ms=result.get("processing_time_ms"),
    )


# ---------------------------------------------------------------------------
# POST /api/chat/{session_id} — 多轮对话
# ---------------------------------------------------------------------------

@router.post("/chat/{session_id}", response_model=ChatResponse)
async def chat_with_session(session_id: str, req: ChatRequest):
    """多轮对话（带会话上下文）"""
    rag = get_rag()
    settings = _settings_signature(req)

    # 从持久化存储恢复记忆
    try:
        _restore_session_memory(rag, session_id, settings)
    except Exception:
        logger.warning("session %s memory restore failed, starting fresh", session_id)

    try:
        result = rag.ask_sync(
            question=req.question,
            mode=req.retrieval_mode.value,
            use_rerank=req.use_rerank,
            use_expansion=req.use_expansion,
            use_rewrite=req.use_rewrite,
            use_decompose=req.use_decompose,
            use_hallucination_check=req.use_hallucination_check,
            top_k=req.top_k,
            source_filter=req.source_filter,
            temperature=req.temperature,
            prompt_name=req.prompt_name,
            detail_level=req.detail_level,
        )
    except Exception as exc:
        logger.exception("chat error for session %s: %s", session_id, exc)
        raise HTTPException(status_code=500, detail=f"问答失败: {exc}")

    # 持久化记忆
    try:
        _save_session_memory(rag, session_id)
    except Exception:
        logger.warning("session %s memory save failed", session_id)

    # 保存消息到会话历史
    try:
        source_dicts = _source_dicts(result.get("sources", []))
        _append_messages(session_id,
            {"role": "user", "content": req.question},
            {"role": "assistant", "content": result["answer"], "sources": source_dicts, "settings": settings},
        )
    except Exception:
        logger.warning("session %s message save failed", session_id)

    return ChatResponse(
        answer=result["answer"],
        status=result["status"],
        sources=[SourceInfo(**s) for s in result.get("sources", [])],
        hallucination_report=[
            HallucinationReport(**item)
            for item in result.get("hallucination_report") or []
        ] if result.get("hallucination_report") is not None else None,
        session_id=session_id,
        processing_time_ms=result.get("processing_time_ms"),
    )


# ---------------------------------------------------------------------------
# POST /api/chat/{session_id}/stream — 流式多轮对话
# ---------------------------------------------------------------------------

@router.post("/chat/{session_id}/stream")
async def chat_stream(session_id: str, req: ChatRequest):
    """流式多轮对话（SSE）"""
    rag = get_rag()
    settings = _settings_signature(req)

    try:
        _restore_session_memory(rag, session_id, settings)
    except Exception:
        logger.warning("session %s memory restore failed", session_id)

    async def event_generator():
        full_answer = ""
        sources_data = []
        try:
            for event_type, data in rag.ask_stream(
                question=req.question,
                mode=req.retrieval_mode.value,
                use_rerank=req.use_rerank,
                use_expansion=req.use_expansion,
                use_rewrite=req.use_rewrite,
                use_decompose=req.use_decompose,
                use_hallucination_check=req.use_hallucination_check,
                top_k=req.top_k,
                source_filter=req.source_filter,
                temperature=req.temperature,
                prompt_name=req.prompt_name,
                detail_level=req.detail_level,
            ):
                if event_type == "token":
                    full_answer += str(data)
                    yield {"event": "token", "data": data}
                elif event_type == "status":
                    yield {"event": "status", "data": data}
                elif event_type == "sources":
                    sources_data = data if isinstance(data, list) else []
                    yield {"event": "sources", "data": json.dumps(data, ensure_ascii=False)}
                elif event_type == "done":
                    meta = data if isinstance(data, dict) else {"answer": str(data)}
                    meta["session_id"] = session_id
                    yield {"event": "done", "data": json.dumps(meta, ensure_ascii=False)}

            _save_session_memory(rag, session_id)

            # 保存消息到会话历史
            try:
                source_dicts = _source_dicts(sources_data)
                _append_messages(session_id,
                    {"role": "user", "content": req.question},
                    {"role": "assistant", "content": full_answer, "sources": source_dicts, "settings": settings},
                )
            except Exception:
                logger.warning("session %s message save failed", session_id)
        except Exception as exc:
            logger.exception("stream error: %s", exc)
            yield {"event": "error", "data": str(exc)}

    return EventSourceResponse(event_generator())


# ---------------------------------------------------------------------------
# 会话管理
# ---------------------------------------------------------------------------

from app.models.session import SessionCreate, SessionInfo, SessionListResponse


@router.post("/sessions", response_model=SessionInfo)
async def create_session(req: SessionCreate):
    """创建新会话"""
    session_id = uuid.uuid4().hex[:16]
    info = SessionInfo(
        id=session_id,
        title=req.title,
        message_count=0,
    )
    _persist_session(info)
    return info


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions():
    """会话列表"""
    sessions = _load_sessions()
    return SessionListResponse(sessions=sessions, total=len(sessions))


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """删除会话及对话记录"""
    sessions = _load_sessions()
    if not any(s.id == session_id for s in sessions):
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    _delete_persisted_session(session_id)
    return {"deleted": session_id}


@router.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    """获取会话的对话历史"""
    from utils.conversation_store import load_all
    all_convs = load_all()
    conv = all_convs.get(session_id)
    if not conv:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    return {"session_id": session_id, "messages": conv.get("messages", [])}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _settings_signature(req: ChatRequest) -> dict:
    return {
        "retrieval_mode": req.retrieval_mode.value,
        "top_k": req.top_k,
        "use_rerank": req.use_rerank,
        "use_expansion": req.use_expansion,
        "use_rewrite": req.use_rewrite,
        "use_decompose": req.use_decompose,
        "use_hallucination_check": req.use_hallucination_check,
        "temperature": req.temperature,
        "prompt_name": req.prompt_name,
        "detail_level": req.detail_level,
        "source_filter": sorted(req.source_filter or []),
    }


def _source_dicts(sources: list) -> list[dict]:
    from app.core.rag_engine import _source_excerpt

    result = []
    for s in sources:
        if hasattr(s, "page_content"):
            meta = s.metadata or {}
            result.append({
                "document": meta.get("source", "?"),
                "score": meta.get("_score", meta.get("score", 0)),
                "content": _source_excerpt(s.page_content),
            })
        else:
            text = s.get("page_content", s.get("content", ""))
            result.append({
                "document": s.get("source", s.get("document", "?")),
                "score": s.get("_score", s.get("score", 0)),
                "content": _source_excerpt(text),
            })
    return result


def _last_assistant_settings(messages: list[dict]) -> dict | None:
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            settings = msg.get("settings")
            return settings if isinstance(settings, dict) else None
    return None


def _restore_session_memory(rag, session_id: str, settings: dict | None = None):
    """从持久化存储恢复对话记忆"""
    from utils.conversation_store import load_all
    all_convs = load_all()
    conv = all_convs.get(session_id)
    messages = conv.get("messages", []) if conv else []
    if settings is not None and messages and _last_assistant_settings(messages) != settings:
        rag.reset_memory()
    elif conv and conv.get("memory_dicts"):
        rag.set_memory_dicts(conv["memory_dicts"])
    else:
        rag.reset_memory()


def _save_session_memory(rag, session_id: str):
    """持久化对话记忆（保留已有消息不覆盖）"""
    from utils.conversation_store import save as save_conv
    from utils.conversation_store import load_all
    all_convs = load_all()
    existing = all_convs.get(session_id, {})
    save_conv({
        "id": session_id,
        "title": existing.get("title", "对话"),
        "messages": existing.get("messages", []),
        "memory_dicts": rag.get_memory_dicts(),
    })


def _append_messages(session_id: str, user_msg: dict, assistant_msg: dict):
    """追加用户和助手消息到会话历史"""
    from utils.conversation_store import save as save_conv
    from utils.conversation_store import load_all
    all_convs = load_all()
    conv = all_convs.get(session_id, {})
    messages = list(conv.get("messages", []))
    messages.append(user_msg)
    messages.append(assistant_msg)
    save_conv({
        "id": session_id,
        "title": conv.get("title", "对话"),
        "messages": messages,
        "memory_dicts": conv.get("memory_dicts", []),
    })


def _persist_session(info: SessionInfo):
    from utils.conversation_store import save as save_conv
    save_conv({
        "id": info.id,
        "title": info.title,
        "messages": [],
        "memory_dicts": [],
    })


def _load_sessions() -> list[SessionInfo]:
    from utils.conversation_store import load_all
    all_convs = load_all()
    return [
        SessionInfo(
            id=cid,
            title=conv.get("title", "新对话"),
            message_count=len(conv.get("messages", [])),
        )
        for cid, conv in all_convs.items()
    ]


def _delete_persisted_session(session_id: str):
    from utils.conversation_store import delete as delete_conv
    try:
        delete_conv(session_id)
    except KeyError:
        raise HTTPException(status_code=400, detail="非法会话 ID")
