"""文档管理 API 路由"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, UploadFile, File

from config import MAX_UPLOAD_FILE_MB
from app.models.document import (
    DocumentInfo,
    DocumentListResponse,
    DocumentTaskInfo,
    DocumentUploadResponse,
    ParseStatus,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["documents"])

SUPPORTED_SUFFIXES = {
    ".txt", ".md", ".csv", ".pdf", ".docx", ".xlsx", ".pptx",
    ".ofd", ".wps", ".et", ".dps", ".doc",
    ".jpg", ".jpeg", ".png", ".webp", ".bmp",
}


# ---------------------------------------------------------------------------
# POST /api/documents/upload — 上传文档
# ---------------------------------------------------------------------------

@router.post("/upload", response_model=list[DocumentUploadResponse])
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(..., description="文档文件列表"),
):
    """批量上传文档，异步解析并向量化"""
    results = []

    for file in files:
        if not file.filename:
            continue

        original_name = Path(file.filename).name
        suffix = Path(original_name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            results.append(DocumentUploadResponse(
                filename=original_name,
                status=ParseStatus.failed,
                message=f"不支持的格式: {suffix}",
            ))
            continue

        # 保存临时文件
        from core.ingest_service import _temporary_upload_path

        content = await file.read()
        max_bytes = MAX_UPLOAD_FILE_MB * 1024 * 1024
        if len(content) > max_bytes:
            results.append(DocumentUploadResponse(
                filename=original_name,
                status=ParseStatus.failed,
                message=f"文件超过大小限制: {MAX_UPLOAD_FILE_MB}MB",
                file_size=_format_size(len(content)),
            ))
            continue

        tmp_path = _temporary_upload_path(original_name)
        tmp_path.parent.mkdir(exist_ok=True)
        tmp_path.write_bytes(content)
        task_id = uuid.uuid4().hex[:16]

        from utils.task_store import create_task
        create_task(
            task_id,
            filename=original_name,
            message="已提交解析任务",
        )

        # 异步后台解析
        background_tasks.add_task(
            _ingest_file_background,
            task_id,
            str(tmp_path),
            original_name,
        )

        results.append(DocumentUploadResponse(
            task_id=task_id,
            filename=original_name,
            status=ParseStatus.parsing,
            message="已提交解析任务",
            file_size=_format_size(len(content)),
        ))

    return results


def _ingest_file_background(task_id: str, file_path: str, original_name: str):
    """后台异步执行文档解析和向量化"""
    from core.ingest_service import ingest_uploaded_files
    from utils.task_store import update_task

    try:
        with open(file_path, "rb") as f:
            content = f.read()

        def progress(stage: str, percent: int, message: str, chunks: int = 0):
            update_task(
                task_id,
                status=ParseStatus.parsing.value if stage != "done" else ParseStatus.done.value,
                stage=stage,
                progress=percent,
                chunks=chunks,
                message=message,
            )

        result = ingest_uploaded_files([(original_name, content)], progress_callback=progress)
        imported = result.get("imported") or []
        skipped = result.get("skipped") or []
        if imported:
            chunks = imported[0].get("chunks", 0)
            from core.rag_runtime import clear_runtime_cache
            clear_runtime_cache()
            update_task(
                task_id,
                status=ParseStatus.done.value,
                stage="done",
                progress=100,
                chunks=chunks,
                message=f"解析完成，导入 {chunks} 个文本块",
            )
        else:
            reason = skipped[0].get("reason", "无可提取文本") if skipped else "无可提取文本"
            update_task(
                task_id,
                status=ParseStatus.failed.value,
                stage="failed",
                progress=100,
                message=reason,
            )
    except Exception as exc:
        logger.exception("background ingest failed for %s: %s", original_name, exc)
        try:
            update_task(
                task_id,
                status=ParseStatus.failed.value,
                stage="failed",
                progress=100,
                message=str(exc),
            )
        except Exception:
            logger.warning("task %s update failed", task_id)
    finally:
        Path(file_path).unlink(missing_ok=True)


@router.get("/tasks", response_model=list[DocumentTaskInfo])
async def list_document_tasks(
    status: list[str] | None = Query(None, description="可重复传入的任务状态筛选"),
    limit: int = Query(50, ge=1, le=200),
):
    """查询最近的后台文档解析任务，用于页面刷新后恢复进度。"""
    from utils.task_store import list_tasks

    return [DocumentTaskInfo(**task) for task in list_tasks(limit=limit, statuses=status)]


@router.get("/tasks/{task_id}", response_model=DocumentTaskInfo)
async def get_document_task(task_id: str):
    """查询后台文档解析任务状态"""
    from utils.task_store import get_task

    try:
        return DocumentTaskInfo(**get_task(task_id))
    except (FileNotFoundError, KeyError):
        raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")


# ---------------------------------------------------------------------------
# GET /api/documents — 文档列表
# ---------------------------------------------------------------------------

@router.get("", response_model=DocumentListResponse)
async def list_documents(
    page: int = 1,
    page_size: int = 20,
    status: str | None = None,
):
    """文档列表（分页 + 状态筛选）"""
    from core.kb_manager import get_kb_stats

    stats = get_kb_stats()

    documents = []
    for f in stats.get("files", []):
        doc = DocumentInfo(
            name=f.get("name", "?"),
            format=f.get("format", "?"),
            chunks=f.get("chunks", 0),
            parse_status=ParseStatus.done,
        )
        if status and doc.parse_status.value != status:
            continue
        documents.append(doc)

    # 分页
    total = len(documents)
    start = (page - 1) * page_size
    documents = documents[start:start + page_size]

    return DocumentListResponse(
        documents=documents,
        total=total,
        total_chunks=stats.get("total_chunks", 0),
        faq_count=stats.get("faq_count", 0),
    )


# ---------------------------------------------------------------------------
# PUT /api/documents/{filename} — 更新文档
# ---------------------------------------------------------------------------

@router.put("/{filename:path}", response_model=DocumentUploadResponse)
async def update_document(
    filename: str,
    file: UploadFile = File(...),
):
    """更新文档：删除旧 chunks → 重新解析 → 向量化"""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"不支持的格式: {suffix}")

    from core.kb_manager import delete_document
    from core.ingest_service import ingest_uploaded_files

    # 删除旧 chunks
    deleted = delete_document(filename)
    logger.info("deleted %d old chunks for %s", deleted, filename)

    # 重新解析
    content = await file.read()
    result = ingest_uploaded_files([(filename, content)])

    if result["total"] == 0:
        raise HTTPException(status_code=500, detail="文档更新失败：无可提取文本")

    imported = result["imported"][0] if result["imported"] else {"chunks": 0}
    return DocumentUploadResponse(
        filename=filename,
        status=ParseStatus.done,
        chunks=imported.get("chunks", 0),
        message=f"更新成功，{deleted} 旧块已替换",
        file_size=_format_size(len(content)),
    )


# ---------------------------------------------------------------------------
# DELETE /api/documents/{filename} — 删除文档
# ---------------------------------------------------------------------------

@router.delete("/{filename:path}")
async def delete_document_endpoint(filename: str):
    """删除文档及对应 chunks"""
    from core.kb_manager import delete_document

    deleted = delete_document(filename)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"文档不存在: {filename}")

    from core.rag_runtime import clear_runtime_cache
    clear_runtime_cache()
    return {"deleted": filename, "chunks_removed": deleted}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _format_size(size_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f}{unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f}TB"
