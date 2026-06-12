"""LLM 客户端 — OpenAI 兼容接口，含超时和重试，支持 api/vllm 后端切换"""

from langchain_openai import ChatOpenAI
from config import (
    API_KEY, API_BASE, LLM_MODEL, TEMPERATURE,
    BACKEND, VLLM_BASE_URL, VLLM_API_KEY, VLLM_LLM_MODEL, VLLM_VISION_MODEL,
    VISION_MODEL,
)

# 超时与重试配置（解决 API 响应慢问题）
REQUEST_TIMEOUT = 90       # 单次请求超时（秒）
MAX_RETRIES = 2            # 最大重试次数


def _resolve_backend_config(model_key: str) -> tuple[str, str, str]:
    """根据 BACKEND 返回 (api_key, base_url, model_name)"""
    if BACKEND == "vllm":
        vllm_models = {"llm": VLLM_LLM_MODEL, "vision": VLLM_VISION_MODEL}
        api_models = {"llm": LLM_MODEL, "vision": VISION_MODEL}
        model = vllm_models.get(model_key, "") or api_models.get(model_key, LLM_MODEL)
        return VLLM_API_KEY, VLLM_BASE_URL, model
    model = VISION_MODEL if model_key == "vision" else LLM_MODEL
    return API_KEY, API_BASE, model


def get_llm(temperature: float | None = None, streaming: bool = False) -> ChatOpenAI:
    api_key, base_url, model = _resolve_backend_config("llm")
    return ChatOpenAI(
        model=model,
        temperature=temperature if temperature is not None else TEMPERATURE,
        api_key=api_key,
        base_url=base_url,
        streaming=streaming,
        request_timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )


def get_vision_llm() -> ChatOpenAI:
    """返回视觉模型实例，用于图片理解和 OCR（支持 api/vllm 后端）"""
    api_key, base_url, model = _resolve_backend_config("vision")
    return ChatOpenAI(
        model=model,
        temperature=0,
        api_key=api_key,
        base_url=base_url,
        request_timeout=120,
        max_retries=2,
    )
