"""视觉处理模块 — 图片理解（describe）与 OCR 文字提取，支持 vLLM / API 后端"""

from __future__ import annotations
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_core.messages import HumanMessage


# ---- Prompts ----

OCR_PROMPT = (
    "请一字不差地提取图片中的所有文字内容，保持原有排版格式。"
    "不要添加任何解释或说明。"
)

DESCRIBE_PROMPT = (
    "请详细描述这张图片的完整内容，包括：\n"
    "1. 所有可见的文字信息（逐字提取，保持原格式）\n"
    "2. 图表类型（如柱状图、折线图、流程图、架构图等）及其展示的数据含义\n"
    "3. 流程图或架构图中各节点和箭头的关系与逻辑\n"
    "4. 图片中各个视觉元素（颜色、形状、位置）的含义\n"
    "5. 表格数据的结构和内容\n\n"
    "请用中文输出，描述应足以让未看到图片的人完全理解其内容。"
)


# ---- Internal ----

def _encode_image(image_bytes: bytes) -> str:
    """将图片 bytes 转为 base64 data URL"""
    encoded = base64.b64encode(image_bytes).decode()
    return f"data:image/png;base64,{encoded}"


# ---- Public API ----


def describe_image(image_bytes: bytes, vision_llm, page_num: int | None = None,
                   image_label: str = "") -> str:
    """使用视觉模型对图片进行全方位理解描述"""
    data_url = _encode_image(image_bytes)
    message = HumanMessage(content=[
        {"type": "text", "text": DESCRIBE_PROMPT},
        {"type": "image_url", "image_url": {"url": data_url}},
    ])
    response = vision_llm.invoke([message])
    prefix = f"\n--- {image_label or f'第{page_num}页'} [图片内容描述] ---\n" if page_num or image_label else ""
    return f"{prefix}{response.content.strip()}"


def ocr_image(image_bytes: bytes, vision_llm, page_num: int | None = None) -> str:
    """使用视觉模型对单页图片做纯文字 OCR"""
    data_url = _encode_image(image_bytes)
    message = HumanMessage(content=[
        {"type": "text", "text": OCR_PROMPT},
        {"type": "image_url", "image_url": {"url": data_url}},
    ])
    response = vision_llm.invoke([message])
    prefix = f"\n--- 第{page_num}页 ---\n" if page_num else ""
    return f"{prefix}{response.content.strip()}"


def process_page_image(image_bytes: bytes, page_num: int, vision_llm,
                       mode: str = "describe") -> str:
    """处理单页图片：根据 mode 分发到 describe 或 ocr"""
    if mode == "ocr":
        return ocr_image(image_bytes, vision_llm, page_num)
    return describe_image(image_bytes, vision_llm, page_num=page_num,
                          image_label=f"第{page_num}页")


def process_page_images_batch(page_images: list[tuple[int, bytes]], vision_llm,
                              mode: str = "describe",
                              concurrency: int = 3,
                              on_progress: callable = None) -> list[str]:
    """并发处理多页图片，返回按页码排序的结果列表。on_progress(completed, total) 可选回调"""
    total = len(page_images)
    results: list[str] = [""] * total
    completed = 0

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {}
        for page_num, img_bytes in page_images:
            future = executor.submit(process_page_image, img_bytes, page_num, vision_llm, mode)
            futures[future] = page_num

        for future in as_completed(futures):
            page_num = futures[future]
            try:
                results[page_num - 1] = future.result()
            except Exception as e:
                results[page_num - 1] = f"\n--- 第{page_num}页 ---\n[视觉处理失败: {e}]"
            completed += 1
            if on_progress:
                on_progress(completed, total)

    return results
