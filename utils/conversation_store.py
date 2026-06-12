import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_CONV_DIR = Path(os.path.dirname(os.path.abspath(__file__))).parent / "conversations"
_DB_PATH = _CONV_DIR / "conversations.sqlite3"
_SAFE_CONV_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_LOCK = threading.Lock()


def _ensure_dir():
    _CONV_DIR.mkdir(parents=True, exist_ok=True)


def _path(conv_id: str) -> Path:
    safe_id = str(conv_id).strip()
    if not _SAFE_CONV_ID.fullmatch(safe_id):
        raise KeyError("invalid conversation id")
    return _CONV_DIR / f"{safe_id}.json"


def _db_path() -> Path:
    _ensure_dir()
    return _DB_PATH


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path())
    conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            messages_json TEXT NOT NULL,
            memory_json TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_conversations_updated_at ON conversations(updated_at DESC)")
    return conn


def _safe_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _clean_source(source: Any) -> dict:
    if isinstance(source, str):
        return {"source": source, "score": 0.0, "content": ""}
    if isinstance(source, dict):
        metadata = source.get("metadata") or {}
        return {
            "source": str(metadata.get("source") or source.get("source") or "?"),
            "score": _safe_float(metadata.get("_score") or source.get("score")),
            "content": str(source.get("page_content") or source.get("content") or ""),
        }
    metadata = getattr(source, "metadata", {}) or {}
    return {
        "source": str(metadata.get("source", "?")),
        "score": _safe_float(metadata.get("_score")),
        "content": str(getattr(source, "page_content", "") or ""),
    }


def _clean_message(message: Any) -> dict:
    if not isinstance(message, dict):
        return {"role": "assistant", "content": str(message), "sources": []}
    cleaned = {
        "role": message.get("role", "assistant"),
        "content": str(message.get("content", "")),
    }
    sources = message.get("sources") or []
    if sources:
        cleaned["sources"] = [_clean_source(src) for src in sources[:10]]
    return cleaned


def _clean_conv(conv: dict) -> dict:
    conv_id = str(conv.get("id", "")).strip()
    if not _SAFE_CONV_ID.fullmatch(conv_id):
        raise KeyError("missing conversation id")
    return {
        "id": conv_id,
        "title": str(conv.get("title") or "新对话"),
        "messages": [_clean_message(msg) for msg in conv.get("messages", [])],
        "memory_dicts": conv.get("memory_dicts") if isinstance(conv.get("memory_dicts"), list) else [],
    }


def save(conv: dict):
    _ensure_dir()
    cleaned = _clean_conv(conv)
    with _LOCK:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, messages_json, memory_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    messages_json=excluded.messages_json,
                    memory_json=excluded.memory_json,
                    updated_at=excluded.updated_at
                """,
                (
                    cleaned["id"],
                    cleaned["title"],
                    json.dumps(cleaned["messages"], ensure_ascii=False),
                    json.dumps(cleaned["memory_dicts"], ensure_ascii=False),
                    time.time(),
                ),
            )


def load_all() -> dict[str, dict]:
    _ensure_dir()
    result = {}
    if _DB_PATH.exists():
        with _connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, messages_json, memory_json
                FROM conversations
                ORDER BY updated_at DESC
                """
            ).fetchall()
        for conv_id, title, messages_json, memory_json in rows:
            try:
                result[conv_id] = _clean_conv({
                    "id": conv_id,
                    "title": title,
                    "messages": json.loads(messages_json or "[]"),
                    "memory_dicts": json.loads(memory_json or "[]"),
                })
            except (json.JSONDecodeError, KeyError, TypeError):
                pass

    # Legacy JSON compatibility: read old files that have not been migrated.
    for p in sorted(_CONV_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with open(p, encoding="utf-8") as f:
                conv = json.load(f)
            cleaned = _clean_conv(conv)
            result.setdefault(cleaned["id"], cleaned)
        except (json.JSONDecodeError, KeyError):
            pass
    return result


def delete(conv_id: str):
    p = _path(conv_id)
    with _LOCK:
        with _connect() as conn:
            conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        if p.exists():
            p.unlink()
