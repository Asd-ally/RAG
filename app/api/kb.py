"""Knowledge-base management API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api", tags=["knowledge-base"])


class FAQCreate(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    answer: str = Field(..., min_length=1, max_length=10000)


class FAQInfo(BaseModel):
    faq_id: str
    question: str


class FAQCreateResponse(BaseModel):
    faq_id: str
    question: str


class DocumentPreviewResponse(BaseModel):
    filename: str
    preview: str


class PromptInfo(BaseModel):
    name: str
    description: str = ""


@router.get("/documents/sources", response_model=list[str])
async def list_sources():
    from core.kb_manager import get_available_sources

    return get_available_sources()


@router.get("/documents/preview/{filename:path}", response_model=DocumentPreviewResponse)
async def document_preview(filename: str):
    from core.kb_manager import get_document_preview

    preview = get_document_preview(filename)
    if preview is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {filename}")
    return DocumentPreviewResponse(filename=filename, preview=preview)


@router.delete("/knowledge-base")
async def clear_kb():
    from core.kb_manager import clear_knowledge_base
    from core.rag_runtime import clear_runtime_cache

    count = clear_knowledge_base()
    clear_runtime_cache()
    return {"cleared_chunks": count}


@router.get("/faq", response_model=list[FAQInfo])
async def list_faq():
    from core.kb_manager import list_faq_entries

    return [FAQInfo(**item) for item in list_faq_entries()]


@router.post("/faq", response_model=FAQCreateResponse)
async def create_faq(req: FAQCreate):
    from core.kb_manager import add_faq_entry
    from core.rag_runtime import clear_runtime_cache

    question = req.question.strip()
    answer = req.answer.strip()
    faq_id = add_faq_entry(question, answer)
    clear_runtime_cache()
    return FAQCreateResponse(faq_id=faq_id, question=question)


@router.delete("/faq/{faq_id}")
async def delete_faq(faq_id: str):
    from core.kb_manager import delete_faq_entry
    from core.rag_runtime import clear_runtime_cache

    deleted = delete_faq_entry(faq_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"FAQ 不存在: {faq_id}")
    clear_runtime_cache()
    return {"deleted": faq_id, "chunks_removed": deleted}


@router.get("/prompts", response_model=list[PromptInfo])
async def list_prompt_templates():
    from app.core.prompt_loader import list_prompts

    return [PromptInfo(**item) for item in list_prompts()]
