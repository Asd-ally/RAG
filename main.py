"""FastAPI 入口 — RAG 知识库问答系统"""

from __future__ import annotations

import logging
import os
import sys
import time

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.kb import router as kb_router
from config import API_AUTH_TOKEN, CORS_ALLOW_CREDENTIALS, CORS_ALLOWED_ORIGINS

# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------

from utils.logging_setup import setup as _setup_logging

_setup_logging()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 生命周期
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("RAG API server starting...")
    yield
    logger.info("RAG API server shutting down...")


# ---------------------------------------------------------------------------
# 中间件
# ---------------------------------------------------------------------------

app = FastAPI(
    title="RAG 知识库问答 API",
    description="基于 LangChain + ChromaDB + 阿里云百炼的企业级 RAG 系统",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials=CORS_ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 挂载静态文件（前端页面）
app.mount("/static", StaticFiles(directory="static", html=True), name="static")


@app.get("/")
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/static/index.html")


def _request_api_token(request: Request) -> str:
    bearer = request.headers.get("authorization", "")
    token = request.headers.get("x-api-key", "")
    if bearer.lower().startswith("bearer "):
        token = bearer[7:].strip()
    return token


# 请求日志中间件
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s → %d (%.1fms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
    )
    return response


@app.middleware("http")
async def require_api_key(request: Request, call_next):
    if not API_AUTH_TOKEN:
        return await call_next(request)
    path = request.url.path
    if not path.startswith("/api/") or path == "/api/health":
        return await call_next(request)

    if _request_api_token(request) != API_AUTH_TOKEN:
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return await call_next(request)


# ---------------------------------------------------------------------------
# 路由注册
# ---------------------------------------------------------------------------

app.include_router(chat_router)
app.include_router(documents_router)
app.include_router(kb_router)


# ---------------------------------------------------------------------------
# 健康检查
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health_check():
    """健康检查"""
    from core.kb_manager import get_kb_stats
    from utils.embeddings_client import get_cache_stats

    stats = get_kb_stats()
    emb_stats = get_cache_stats()

    return JSONResponse({
        "status": "ok",
        "chroma_total_chunks": stats.get("total_chunks", 0),
        "chroma_documents": len(stats.get("files", [])),
        "faq_count": stats.get("faq_count", 0),
        "embedding_cache": emb_stats,
    })
