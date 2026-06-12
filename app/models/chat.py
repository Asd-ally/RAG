"""对话相关数据模型"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChainType(str, Enum):
    stuff = "stuff"
    map_reduce = "map_reduce"
    refine = "refine"


class RetrievalMode(str, Enum):
    vector = "vector"
    hybrid = "hybrid"


class ChatRequest(BaseModel):
    """单轮 / 多轮对话请求"""

    question: str = Field(..., min_length=1, max_length=5000, description="用户问题")
    session_id: str | None = Field(None, description="会话 ID，不传则为单轮问答")
    retrieval_mode: RetrievalMode = Field(RetrievalMode.hybrid, description="检索模式")
    top_k: int = Field(5, ge=1, le=20, description="返回文档数")
    use_rerank: bool = Field(True, description="是否启用重排序")
    use_expansion: bool = Field(False, description="是否启用查询扩展")
    use_rewrite: bool = Field(True, description="是否启用查询改写")
    use_decompose: bool = Field(True, description="是否启用子问题拆解")
    use_hallucination_check: bool = Field(False, description="是否启用幻觉检测")
    chain_type: ChainType = Field(ChainType.stuff, description="文档合并策略")
    temperature: float = Field(0.0, ge=0.0, le=1.0, description="生成温度")
    detail_level: Literal["concise", "normal", "detailed"] = Field(
        "normal",
        description="回答详略程度",
    )
    prompt_name: str = Field(
        "default",
        min_length=1,
        max_length=40,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Prompt 模板名称",
    )
    source_filter: list[str] | None = Field(None, description="限定检索的文档源名称列表")


class SourceInfo(BaseModel):
    """引用来源信息"""

    document: str = Field(..., description="文档名")
    chunk_id: str | None = Field(None, description="块 ID")
    paragraph_index: int | None = Field(None, description="段落序号")
    page_number: int | None = Field(None, description="页码")
    content: str = Field(..., description="引用片段内容")
    score: float = Field(..., description="相关度分数")


class HallucinationReport(BaseModel):
    """幻觉检测报告"""

    sentence: str = Field(..., description="被检测的句子")
    supported: bool = Field(..., description="是否有检索结果支撑")
    confidence: float = Field(..., description="置信度 0-1")
    best_match: str | None = Field(None, description="最佳匹配的文档片段")


class ChatResponse(BaseModel):
    """对话响应"""

    answer: str = Field(..., description="回答文本")
    status: str = Field("answered", description="answered / refused / error")
    sources: list[SourceInfo] = Field(default_factory=list)
    hallucination_report: list[HallucinationReport] | None = Field(None)
    session_id: str | None = Field(None)
    processing_time_ms: float | None = Field(None)


class StreamEvent(BaseModel):
    """SSE 流式事件"""

    event: str = Field(..., description="status / token / sources / done / error")
    data: str | dict[str, Any] = Field(..., description="事件数据")
