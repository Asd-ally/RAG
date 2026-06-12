"""Small SQLite-backed task store for background document ingestion."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_TASK_DIR = Path(os.path.dirname(os.path.abspath(__file__))).parent / "cache" / "tasks"
_DB_PATH = _TASK_DIR / "tasks.sqlite3"
_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _ensure_dir() -> None:
    _TASK_DIR.mkdir(parents=True, exist_ok=True)


def _path(task_id: str) -> Path:
    safe_id = str(task_id).strip()
    if not safe_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in safe_id):
        raise KeyError("invalid task id")
    return _TASK_DIR / f"{safe_id}.json"


def _db_path() -> Path:
    _ensure_dir()
    return _DB_PATH


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path())
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            status TEXT NOT NULL,
            message TEXT NOT NULL,
            stage TEXT NOT NULL DEFAULT '',
            progress INTEGER NOT NULL DEFAULT 0,
            chunks INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    for ddl in [
        "ALTER TABLE tasks ADD COLUMN stage TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE tasks ADD COLUMN progress INTEGER NOT NULL DEFAULT 0",
    ]:
        try:
            conn.execute(ddl)
        except sqlite3.OperationalError:
            pass
    conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_updated_at ON tasks(updated_at DESC)")
    return conn


def mark_stale_tasks_failed(stale_minutes: int | None = None) -> int:
    """Mark abandoned parsing tasks as failed so the UI does not show them forever."""
    _ensure_dir()
    if stale_minutes is None:
        from config import TASK_STALE_MINUTES
        stale_minutes = TASK_STALE_MINUTES
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=max(5, int(stale_minutes)))
    failed_at = _now()
    message = f"任务超过 {stale_minutes} 分钟未更新，已自动标记失败"

    with _LOCK:
        with _connect() as conn:
            rows = conn.execute(
                """
                SELECT id, updated_at
                FROM tasks
                WHERE status IN ('pending', 'parsing')
                """
            ).fetchall()
            stale_ids = [
                task_id for task_id, updated_at in rows
                if (parsed := _parse_dt(updated_at)) is not None and parsed < cutoff
            ]
            if not stale_ids:
                return 0
            placeholders = ",".join("?" for _ in stale_ids)
            conn.execute(
                f"""
                UPDATE tasks
                SET status = 'failed',
                    stage = 'failed',
                    progress = 100,
                    message = ?,
                    updated_at = ?
                WHERE id IN ({placeholders})
                """,
                [message, failed_at, *stale_ids],
            )
            return len(stale_ids)


def create_task(task_id: str, *, filename: str, status: str = "parsing", message: str = "") -> dict[str, Any]:
    task = {
        "id": task_id,
        "filename": filename,
        "status": status,
        "message": message,
        "stage": "queued",
        "progress": 0,
        "chunks": 0,
        "created_at": _now(),
        "updated_at": _now(),
    }
    save_task(task)
    return task


def save_task(task: dict[str, Any]) -> None:
    _ensure_dir()
    task = dict(task)
    task["updated_at"] = _now()
    with _LOCK:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (id, filename, status, message, stage, progress, chunks, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    filename=excluded.filename,
                    status=excluded.status,
                    message=excluded.message,
                    stage=excluded.stage,
                    progress=excluded.progress,
                    chunks=excluded.chunks,
                    updated_at=excluded.updated_at
                """,
                (
                    task["id"],
                    str(task.get("filename", "")),
                    str(task.get("status", "parsing")),
                    str(task.get("message", "")),
                    str(task.get("stage", "")),
                    int(task.get("progress", 0) or 0),
                    int(task.get("chunks", 0) or 0),
                    str(task.get("created_at") or _now()),
                    task["updated_at"],
                ),
            )


def update_task(task_id: str, **updates: Any) -> dict[str, Any]:
    task = get_task(task_id)
    task.update(updates)
    save_task(task)
    return task


def get_task(task_id: str) -> dict[str, Any]:
    # Validate the ID and preserve legacy JSON compatibility.
    path = _path(task_id)
    mark_stale_tasks_failed()
    if _DB_PATH.exists():
        with _connect() as conn:
            row = conn.execute(
                """
                SELECT id, filename, status, message, stage, progress, chunks, created_at, updated_at
                FROM tasks
                WHERE id = ?
                """,
                (task_id,),
            ).fetchone()
        if row:
            return {
                "id": row[0],
                "filename": row[1],
                "status": row[2],
                "message": row[3],
                "stage": row[4],
                "progress": row[5],
                "chunks": row[6],
                "created_at": row[7],
                "updated_at": row[8],
            }

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_tasks(limit: int = 50, statuses: list[str] | None = None) -> list[dict[str, Any]]:
    _ensure_dir()
    mark_stale_tasks_failed()
    tasks: list[dict[str, Any]] = []
    status_set = set(statuses or [])
    if _DB_PATH.exists():
        with _connect() as conn:
            query = """
                SELECT id, filename, status, message, stage, progress, chunks, created_at, updated_at
                FROM tasks
            """
            params: list[Any] = []
            if status_set:
                placeholders = ",".join("?" for _ in status_set)
                query += f" WHERE status IN ({placeholders})"
                params.extend(status_set)
            query += " ORDER BY updated_at DESC LIMIT ?"
            params.append(max(1, int(limit or 50)))
            rows = conn.execute(query, params).fetchall()
        return [
            {
                "id": row[0],
                "filename": row[1],
                "status": row[2],
                "message": row[3],
                "stage": row[4],
                "progress": row[5],
                "chunks": row[6],
                "created_at": row[7],
                "updated_at": row[8],
            }
            for row in rows
        ]

    for path in sorted(_TASK_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if len(tasks) >= limit:
            break
        try:
            task = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if status_set and task.get("status") not in status_set:
            continue
        tasks.append(task)
    return tasks
