"""对话记忆 — Redis 热层 + SQL 冷层（可降级到 SQLite/JSON）

热层 Redis：活跃会话的最近 N 轮对话，TTL 自动过期
冷层 SQL：全量对话日志持久化，支持审计追溯
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Redis 配置
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
REDIS_TTL_SECONDS = int(os.getenv("REDIS_TTL_SECONDS", "1800"))  # 30 分钟

# SQL 配置
DATABASE_URL = os.getenv("DATABASE_URL", "")

# 是否启用双层存储
USE_REDIS = os.getenv("USE_REDIS", "false").lower() == "true"
USE_SQL = os.getenv("USE_SQL", "false").lower() == "true"

# 降级模式：Redis/SQL 不可用时使用文件存储
FALLBACK_TO_FILE = True


# ---------------------------------------------------------------------------
# Redis 热层
# ---------------------------------------------------------------------------

class RedisMemoryStore:
    """Redis 活跃会话热存储"""

    def __init__(self):
        self._redis = None

    @property
    def redis(self):
        if self._redis is None:
            try:
                import redis.asyncio as aioredis
                self._redis = aioredis.from_url(REDIS_URL, decode_responses=True)
            except ImportError:
                logger.warning("redis not installed, hot memory disabled")
                self._redis = False
            except Exception as exc:
                logger.warning("redis connection failed: %s", exc)
                self._redis = False
        return self._redis if self._redis is not False else None

    async def get(self, session_id: str) -> list[dict] | None:
        if not USE_REDIS or self.redis is None:
            return None
        try:
            key = _redis_key(session_id)
            data = await self.redis.get(key)
            if data:
                return json.loads(data)
        except Exception as exc:
            logger.warning("redis get failed: %s", exc)
        return None

    async def set(self, session_id: str, messages: list[dict]):
        if not USE_REDIS or self.redis is None:
            return
        try:
            key = _redis_key(session_id)
            await self.redis.setex(key, REDIS_TTL_SECONDS, json.dumps(messages, ensure_ascii=False))
        except Exception as exc:
            logger.warning("redis set failed: %s", exc)

    async def delete(self, session_id: str):
        if not USE_REDIS or self.redis is None:
            return
        try:
            await self.redis.delete(_redis_key(session_id))
        except Exception:
            pass


def _redis_key(session_id: str) -> str:
    return f"session:{session_id}:messages"


# ---------------------------------------------------------------------------
# SQL 冷层
# ---------------------------------------------------------------------------

SQL_CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS conversations (
    id VARCHAR(36) PRIMARY KEY,
    title VARCHAR(200) NOT NULL DEFAULT '新对话',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    conversation_id VARCHAR(36) NOT NULL,
    role ENUM('user', 'assistant') NOT NULL,
    content TEXT NOT NULL,
    sources JSON DEFAULT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
"""


class SQLConversationStore:
    """SQL 对话冷存储 — 支持 MySQL / PostgreSQL / SQLite"""

    def __init__(self):
        self._conn = None
        self._db_type = None

    def _get_connection(self):
        if self._conn is not None:
            return self._conn

        if not USE_SQL:
            return None

        db_url = DATABASE_URL

        # 无外部数据库时使用 SQLite 作为个人部署方案
        if not db_url:
            db_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "conversations.db",
            )
            db_url = f"sqlite:///{db_path}"

        try:
            if db_url.startswith("sqlite"):
                import sqlite3
                self._db_type = "sqlite"
                db_path = db_url.replace("sqlite:///", "")
                self._conn = sqlite3.connect(db_path, check_same_thread=False)
                self._conn.row_factory = sqlite3.Row
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA foreign_keys=ON")
                self._init_sqlite_tables()
            else:
                # MySQL / PostgreSQL
                import sqlalchemy
                engine = sqlalchemy.create_engine(db_url)
                self._conn = engine
                self._db_type = "sqlalchemy"
                self._init_sql_tables()
        except Exception as exc:
            logger.warning("SQL connection failed: %s", exc)
            self._conn = None

        return self._conn

    def _init_sqlite_tables(self):
        for stmt in SQL_CREATE_TABLES.split(";"):
            stmt = stmt.strip()
            if stmt:
                try:
                    self._conn.execute(stmt)
                except Exception:
                    pass  # 表已存在

    def _init_sql_tables(self):
        with self._conn.begin() as conn:
            for stmt in SQL_CREATE_TABLES.split(";"):
                stmt = stmt.strip()
                if stmt:
                    try:
                        conn.execute(stmt)
                    except Exception:
                        pass

    def save_conversation(self, conv_id: str, title: str = "新对话"):
        conn = self._get_connection()
        if conn is None:
            return
        try:
            if self._db_type == "sqlite":
                conn.execute(
                    "INSERT OR REPLACE INTO conversations (id, title, updated_at) VALUES (?, ?, ?)",
                    (conv_id, title, datetime.now(timezone.utc).isoformat()),
                )
                conn.commit()
        except Exception as exc:
            logger.warning("save conversation failed: %s", exc)

    def save_message(self, conv_id: str, role: str, content: str, sources: list | None = None):
        conn = self._get_connection()
        if conn is None:
            return
        try:
            if self._db_type == "sqlite":
                conn.execute(
                    "INSERT INTO messages (conversation_id, role, content, sources) VALUES (?, ?, ?, ?)",
                    (conv_id, role, content, json.dumps(sources or [], ensure_ascii=False)),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (datetime.now(timezone.utc).isoformat(), conv_id),
                )
                conn.commit()
        except Exception as exc:
            logger.warning("save message failed: %s", exc)

    def get_messages(self, conv_id: str, limit: int = 50) -> list[dict]:
        conn = self._get_connection()
        if conn is None:
            return []
        try:
            if self._db_type == "sqlite":
                rows = conn.execute(
                    "SELECT role, content, sources, created_at FROM messages "
                    "WHERE conversation_id = ? ORDER BY created_at ASC LIMIT ?",
                    (conv_id, limit),
                ).fetchall()
                return [
                    {
                        "role": row["role"],
                        "content": row["content"],
                        "sources": json.loads(row["sources"]) if row["sources"] else [],
                    }
                    for row in rows
                ]
        except Exception as exc:
            logger.warning("get messages failed: %s", exc)
        return []

    def delete_conversation(self, conv_id: str):
        conn = self._get_connection()
        if conn is None:
            return
        try:
            if self._db_type == "sqlite":
                conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
                conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
                conn.commit()
        except Exception as exc:
            logger.warning("delete conversation failed: %s", exc)

    def list_conversations(self) -> list[dict]:
        conn = self._get_connection()
        if conn is None:
            return []
        try:
            if self._db_type == "sqlite":
                rows = conn.execute(
                    "SELECT c.id, c.title, c.created_at, c.updated_at, "
                    "(SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) as msg_count "
                    "FROM conversations c ORDER BY c.updated_at DESC"
                ).fetchall()
                return [
                    {
                        "id": row["id"],
                        "title": row["title"],
                        "message_count": row["msg_count"],
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                    }
                    for row in rows
                ]
        except Exception as exc:
            logger.warning("list conversations failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# 统一记忆门面
# ---------------------------------------------------------------------------

class MemoryFacade:
    """统一记忆接口：Redis 热 → SQL 冷 → JSON 文件降级"""

    def __init__(self):
        self.redis = RedisMemoryStore() if USE_REDIS else None
        self.sql = SQLConversationStore() if USE_SQL else None

    async def load(self, session_id: str) -> list[dict] | None:
        # 1. Redis 热层
        if self.redis:
            messages = await self.redis.get(session_id)
            if messages:
                return messages

        # 2. SQL 冷层
        if self.sql:
            messages = self.sql.get_messages(session_id)
            if messages:
                # 回写 Redis
                if self.redis:
                    await self.redis.set(session_id, messages)
                return messages

        # 3. JSON 文件降级
        if FALLBACK_TO_FILE:
            from utils.conversation_store import load_all
            all_convs = load_all()
            conv = all_convs.get(session_id)
            if conv:
                return conv.get("messages", [])

        return None

    async def save(self, session_id: str, messages: list[dict]):
        # 双写
        if self.redis:
            await self.redis.set(session_id, messages)
        if self.sql:
            for msg in messages[-2:]:  # 只写最新的 user + assistant
                self.sql.save_message(
                    session_id,
                    msg.get("role", "assistant"),
                    str(msg.get("content", ""))[:10000],
                    msg.get("sources"),
                )

    async def delete(self, session_id: str):
        if self.redis:
            await self.redis.delete(session_id)
        if self.sql:
            self.sql.delete_conversation(session_id)
        if FALLBACK_TO_FILE:
            from utils.conversation_store import delete as delete_conv
            delete_conv(session_id)
