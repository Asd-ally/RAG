"""文档管理数据模型"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ParseStatus(str, Enum):
    pending = "pending"
    parsing = "parsing"
    done = "done"
    failed = "failed"


class DocumentUploadResponse(BaseModel):
    """文档上传响应"""

    task_id: str | None = Field(None, description="后台解析任务 ID")
    filename: str = Field(..., description="文件名")
    status: ParseStatus = Field(..., description="解析状态")
    chunks: int = Field(0, description="切分块数")
    message: str = Field("", description="状态信息")
    file_size: str = Field("", description="文件大小")


class DocumentTaskInfo(BaseModel):
    """文档后台解析任务信息"""

    id: str = Field(..., description="任务 ID")
    filename: str = Field(..., description="文件名")
    status: ParseStatus = Field(..., description="解析状态")
    message: str = Field("", description="状态信息")
    stage: str = Field("", description="当前阶段")
    progress: int = Field(0, ge=0, le=100, description="解析进度百分比")
    chunks: int = Field(0, description="切分块数")
    created_at: str = Field("", description="创建时间")
    updated_at: str = Field("", description="更新时间")


class DocumentInfo(BaseModel):
    """文档信息"""

    name: str = Field(..., description="文件名")
    format: str = Field(..., description="文件格式")
    chunks: int = Field(0, description="块数量")
    parse_status: ParseStatus = Field(ParseStatus.done, description="解析状态")
    file_size: str = Field("", description="文件大小")
    created_at: datetime | None = Field(None)
    updated_at: datetime | None = Field(None)


class DocumentUpdateRequest(BaseModel):
    """文档更新请求 — 上传新版本文件触发重新解析"""

    pass  # 文件通过 multipart/form-data 上传，无需额外字段


class DocumentListResponse(BaseModel):
    """文档列表响应"""

    documents: list[DocumentInfo] = Field(default_factory=list)
    total: int = Field(0)
    total_chunks: int = Field(0)
    faq_count: int = Field(0)


class DocumentStatus(str, Enum):
    """文档状态（兼容旧代码）"""

    success = "success"
    failed = "failed"
