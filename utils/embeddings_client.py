"""Embedding 客户端 — OpenAI 兼容接口，含超时、重试和本地 SQLite 缓存"""

import hashlib
import json
import sqlite3
import os

from config import (
    API_KEY, API_BASE, EMBEDDING_MODEL,
    EMBEDDING_CACHE_ENABLED, EMBEDDING_CACHE_DIR,
)

REQUEST_TIMEOUT = 60
MAX_RETRIES = 2

_embeddings = None


class CachedEmbeddings:
    """带本地 SQLite 缓存的 Embedding 包装器，减少重复 API 调用"""

    def __init__(self, base):
        self._base = base
        self._hits = 0
        self._misses = 0
        self._db_path = os.path.join(EMBEDDING_CACHE_DIR, "embedding_cache.db")
        os.makedirs(EMBEDDING_CACHE_DIR, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS emb_cache (
                    cache_key TEXT PRIMARY KEY,
                    embedding TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_model ON emb_cache(model)")

    def _make_key(self, text: str) -> str:
        return hashlib.md5(f"{text}|{EMBEDDING_MODEL}".encode()).hexdigest()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not EMBEDDING_CACHE_ENABLED:
            return self._base.embed_documents(texts)

        results = [None] * len(texts)
        missing_texts = []
        missing_indices = []

        with sqlite3.connect(self._db_path) as conn:
            for i, text in enumerate(texts):
                key = self._make_key(text)
                row = conn.execute(
                    "SELECT embedding FROM emb_cache WHERE cache_key = ?", (key,)
                ).fetchone()
                if row:
                    results[i] = json.loads(row[0])
                    self._hits += 1
                else:
                    missing_texts.append(text)
                    missing_indices.append(i)
                    self._misses += 1

        if missing_texts:
            new_embs = self._base.embed_documents(missing_texts)
            with sqlite3.connect(self._db_path) as conn:
                for idx, emb in zip(missing_indices, new_embs):
                    results[idx] = emb
                    key = self._make_key(texts[idx])
                    conn.execute(
                        "INSERT OR REPLACE INTO emb_cache (cache_key, embedding, model) VALUES (?, ?, ?)",
                        (key, json.dumps(emb), EMBEDDING_MODEL),
                    )

        return results

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "total": total,
            "hit_rate": f"{self._hits / max(total, 1) * 100:.1f}%" if total else "0%",
        }


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_openai import OpenAIEmbeddings

        base = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=API_KEY,
            base_url=API_BASE,
            request_timeout=REQUEST_TIMEOUT,
            max_retries=MAX_RETRIES,
            check_embedding_ctx_length=False,
            chunk_size=20,
        )
        _embeddings = CachedEmbeddings(base) if EMBEDDING_CACHE_ENABLED else base
    return _embeddings


def get_cache_stats() -> dict:
    """获取 embedding 缓存命中统计"""
    emb = get_embeddings()
    if isinstance(emb, CachedEmbeddings):
        return emb.stats
    return {"hits": 0, "misses": 0, "total": 0, "hit_rate": "cache disabled"}
