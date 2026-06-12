"""会话数据模型"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class SessionCreate(BaseModel):
    """创建会话请求"""

    title: str = Field("新对话", max_length=200, description="会话标题")


class SessionInfo(BaseModel):
    """会话信息"""

    id: str = Field(..., description="会话 ID")
    title: str = Field(..., description="会话标题")
    message_count: int = Field(0, description="消息数量")
    created_at: datetime | None = Field(None)
    updated_at: datetime | None = Field(None)


class SessionListResponse(BaseModel):
    """会话列表"""

    sessions: list[SessionInfo] = Field(default_factory=list)
    total: int = Field(0)
