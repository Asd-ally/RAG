"""RAG unified configuration with startup validation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # API
    api_key: str = Field("", validation_alias="OPENAI_API_KEY")
    api_base: str = Field(
        "https://dashscope.aliyuncs.com/compatible-mode",
        validation_alias="OPENAI_API_BASE",
    )

    # Runtime
    backend: Literal["api", "vllm"] = Field("api", validation_alias="BACKEND")
    background_workers: int = Field(4, ge=1, le=64, validation_alias="BACKGROUND_WORKERS")
    chat_render_limit: int = Field(12, ge=1, le=200, validation_alias="CHAT_RENDER_LIMIT")
    chat_message_preview_chars: int = Field(12000, ge=200, validation_alias="CHAT_MESSAGE_PREVIEW_CHARS")
    chat_user_message_preview_chars: int = Field(600, ge=50, validation_alias="CHAT_USER_MESSAGE_PREVIEW_CHARS")
    chat_poll_interval: float = Field(3.0, ge=0.2, le=60.0, validation_alias="CHAT_POLL_INTERVAL")
    max_upload_file_mb: int = Field(50, ge=1, le=2048, validation_alias="MAX_UPLOAD_FILE_MB")
    task_stale_minutes: int = Field(60, ge=5, le=1440, validation_alias="TASK_STALE_MINUTES")

    # HTTP / CORS
    cors_allowed_origins: list[str] = Field(default_factory=lambda: ["*"], validation_alias="CORS_ALLOWED_ORIGINS")
    cors_allow_credentials: bool = Field(False, validation_alias="CORS_ALLOW_CREDENTIALS")
    api_auth_token: str = Field("", validation_alias="API_AUTH_TOKEN")

    # vLLM
    vllm_base_url: str = Field("http://localhost:8000/v1", validation_alias="VLLM_BASE_URL")
    vllm_api_key: str = Field("vllm", validation_alias="VLLM_API_KEY")
    vllm_llm_model: str = Field("", validation_alias="VLLM_LLM_MODEL")
    vllm_vision_model: str = Field("", validation_alias="VLLM_VISION_MODEL")

    # Models
    llm_model: str = Field("qwen3.6-plus", validation_alias="LLM_MODEL")
    embedding_model: str = Field("text-embedding-v4", validation_alias="EMBEDDING_MODEL")
    temperature: float = Field(0.0, ge=0.0, le=1.0, validation_alias="TEMPERATURE")

    # Paths
    chroma_persist_dir: str = Field(str(_ROOT / "chroma_db"), validation_alias="CHROMA_PERSIST_DIR")
    embedding_cache_enabled: bool = Field(True, validation_alias="EMBEDDING_CACHE_ENABLED")
    embedding_cache_dir: str = Field(str(_ROOT / "cache"), validation_alias="EMBEDDING_CACHE_DIR")

    # Chunking
    chunk_mode: Literal["semantic", "recursive"] = Field("semantic", validation_alias="CHUNK_MODE")
    chunk_size: int = Field(1000, ge=100, le=5000, validation_alias="CHUNK_SIZE")
    chunk_overlap: int = Field(150, ge=0, le=1000, validation_alias="CHUNK_OVERLAP")
    semantic_min_chunk: int = Field(200, ge=20, le=5000, validation_alias="SEMANTIC_MIN_CHUNK")
    semantic_percentile: int = Field(85, ge=1, le=99, validation_alias="SEMANTIC_PERCENTILE")

    # Retrieval
    top_k: int = Field(5, ge=1, le=50, validation_alias="TOP_K")
    fetch_k: int = Field(30, ge=1, le=500, validation_alias="FETCH_K")
    similarity_threshold: float = Field(0.30, ge=0.0, le=1.0, validation_alias="SIMILARITY_THRESHOLD")
    hybrid_bm25_weight: float = Field(0.30, ge=0.0, le=1.0, validation_alias="HYBRID_BM25_WEIGHT")
    hybrid_vector_weight: float = Field(0.70, ge=0.0, le=1.0, validation_alias="HYBRID_VECTOR_WEIGHT")
    retrieval_source_diversity_enabled: bool = Field(False, validation_alias="RETRIEVAL_SOURCE_DIVERSITY_ENABLED")
    retrieval_source_max_per_source: int = Field(2, ge=1, le=20, validation_alias="RETRIEVAL_SOURCE_MAX_PER_SOURCE")
    query_expansion_count: int = Field(3, ge=1, le=10, validation_alias="QUERY_EXPANSION_COUNT")

    # Rerank
    rerank_api_model: str = Field("qwen3-rerank", validation_alias="RERANK_API_MODEL")
    rerank_api_enabled: bool = Field(True, validation_alias="RERANK_API_ENABLED")
    cross_encoder_model: str = Field("BAAI/bge-reranker-v2-m3", validation_alias="CROSS_ENCODER_MODEL")
    cross_encoder_top_n: int = Field(20, ge=1, le=200, validation_alias="CROSS_ENCODER_TOP_N")
    rerank_top_n: int = Field(5, ge=1, le=50, validation_alias="RERANK_TOP_N")
    rerank_score_threshold: float = Field(0.05, ge=0.0, le=1.0, validation_alias="RERANK_SCORE_THRESHOLD")
    rerank_relative_threshold: float = Field(0.10, ge=0.0, le=1.0, validation_alias="RERANK_RELATIVE_THRESHOLD")

    # Vision
    vision_mode: Literal["ocr", "describe"] = Field("describe", validation_alias="VISION_MODE")
    vision_model: str = Field("", validation_alias="VISION_MODEL")
    ocr_model: str = Field("qwen-vl-ocr", validation_alias="OCR_MODEL")
    vision_enabled: bool = Field(True, validation_alias="VISION_ENABLED")
    vision_min_text_length: int = Field(200, ge=0, validation_alias="VISION_MIN_TEXT_LENGTH")
    vision_page_concurrency: int = Field(3, ge=1, le=32, validation_alias="VISION_PAGE_CONCURRENCY")
    vision_dpi: int = Field(150, ge=72, le=400, validation_alias="VISION_DPI")

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, value):
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("api_auth_token")
    @classmethod
    def _strip_auth_token(cls, value: str) -> str:
        return value.strip()


settings = Settings()

# ====== API 配置 ======
API_KEY = settings.api_key
API_BASE = settings.api_base

# ====== Backend 选择 ======
BACKEND = settings.backend
BACKGROUND_WORKERS = settings.background_workers
CHAT_RENDER_LIMIT = settings.chat_render_limit
CHAT_MESSAGE_PREVIEW_CHARS = settings.chat_message_preview_chars
CHAT_USER_MESSAGE_PREVIEW_CHARS = settings.chat_user_message_preview_chars
CHAT_POLL_INTERVAL = settings.chat_poll_interval
MAX_UPLOAD_FILE_MB = settings.max_upload_file_mb
TASK_STALE_MINUTES = settings.task_stale_minutes

# ====== HTTP / CORS ======
CORS_ALLOWED_ORIGINS = settings.cors_allowed_origins
CORS_ALLOW_CREDENTIALS = settings.cors_allow_credentials
API_AUTH_TOKEN = settings.api_auth_token

# ====== vLLM 配置 ======
VLLM_BASE_URL = settings.vllm_base_url
VLLM_API_KEY = settings.vllm_api_key
VLLM_LLM_MODEL = settings.vllm_llm_model
VLLM_VISION_MODEL = settings.vllm_vision_model

# ====== 模型参数 ======
LLM_MODEL = settings.llm_model
EMBEDDING_MODEL = settings.embedding_model
TEMPERATURE = settings.temperature

# ====== 路径 ======
CHROMA_PERSIST_DIR = settings.chroma_persist_dir

# ====== Collection 拆分 ======
COLLECTION_FAQ = "faq"
COLLECTION_DOCUMENTS = "documents"
SEARCH_COLLECTIONS = [COLLECTION_FAQ, COLLECTION_DOCUMENTS]

# ====== Embedding 缓存 ======
EMBEDDING_CACHE_ENABLED = settings.embedding_cache_enabled
EMBEDDING_CACHE_DIR = settings.embedding_cache_dir

# ====== 切分参数 ======
CHUNK_MODE = settings.chunk_mode
CHUNK_SIZE = settings.chunk_size
CHUNK_OVERLAP = settings.chunk_overlap
SEMANTIC_MIN_CHUNK = settings.semantic_min_chunk
SEMANTIC_PERCENTILE = settings.semantic_percentile

# ====== 检索参数 ======
TOP_K = settings.top_k
FETCH_K = settings.fetch_k
SIMILARITY_THRESHOLD = settings.similarity_threshold

# ====== 混合检索 ======
HYBRID_BM25_WEIGHT = settings.hybrid_bm25_weight
HYBRID_VECTOR_WEIGHT = settings.hybrid_vector_weight
RETRIEVAL_SOURCE_DIVERSITY_ENABLED = settings.retrieval_source_diversity_enabled
RETRIEVAL_SOURCE_MAX_PER_SOURCE = settings.retrieval_source_max_per_source

# ====== 查询扩展 ======
QUERY_EXPANSION_COUNT = settings.query_expansion_count

# ====== 重排序 ======
RERANK_API_MODEL = settings.rerank_api_model
RERANK_API_ENABLED = settings.rerank_api_enabled
CROSS_ENCODER_MODEL = settings.cross_encoder_model
CROSS_ENCODER_TOP_N = settings.cross_encoder_top_n
RERANK_TOP_N = settings.rerank_top_n
RERANK_SCORE_THRESHOLD = settings.rerank_score_threshold
RERANK_RELATIVE_THRESHOLD = settings.rerank_relative_threshold

# ====== 视觉识别 ======
VISION_MODE = settings.vision_mode
VISION_MODEL = settings.vision_model or settings.ocr_model
VISION_ENABLED = settings.vision_enabled
VISION_MIN_TEXT_LENGTH = settings.vision_min_text_length
VISION_PAGE_CONCURRENCY = settings.vision_page_concurrency
VISION_DPI = settings.vision_dpi
