"""多格式文档解析器 — PDF/DOCX/XLSX/PPTX/OFD/WPS/TXT/MD/CSV"""

import logging
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

logger = logging.getLogger(__name__)


def _extract_text_from_xml(xml_bytes: bytes) -> str:
    """从任意 XML 字节中提取所有文本节点的内容"""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return ""
    texts = []
    for elem in root.iter():
        if elem.text and elem.text.strip():
            texts.append(elem.text.strip())
    return "\n".join(texts)


def _render_page_image(page, dpi: int = 150) -> bytes:
    """PyMuPDF 页面渲染为 PNG 图片 bytes"""
    pix = page.get_pixmap(dpi=dpi)
    return pix.tobytes("png")


def _ocr_page_image(image_bytes: bytes, page_num: int, vision_llm) -> str:
    """调用视觉模型对单页图片处理"""
    from utils.vision import process_page_image
    from config import VISION_MODE
    return process_page_image(image_bytes, page_num, vision_llm, mode=VISION_MODE)


def _pdf_needs_vision(text: str, page_count: int, min_chars_per_page: int = 200) -> bool:
    """判断 PDF 是否需要视觉处理：平均每页文字低于阈值"""
    if page_count == 0:
        return False
    return len(text.strip()) < min_chars_per_page * page_count



def parse_pdf_with_vision(file_path: str, dpi: int = 150, concurrency: int = 3,
                          mode: str = "describe") -> str:
    """使用视觉模型对 PDF 逐页处理（OCR 或图片理解描述）"""
    from config import VISION_ENABLED
    from utils.vision import process_page_images_batch

    if not VISION_ENABLED:
        return ""

    from utils.llm_client import get_vision_llm
    import fitz

    vision_llm = get_vision_llm()
    doc = fitz.open(file_path)

    page_images = []
    for i, page in enumerate(doc):
        page_images.append((i + 1, _render_page_image(page, dpi=dpi)))
    doc.close()

    results = process_page_images_batch(page_images, vision_llm, mode, concurrency)
    return "\n".join(results)



def parse_pdf(file_path: str) -> str:
    import fitz
    from config import VISION_ENABLED, VISION_MIN_TEXT_LENGTH, VISION_PAGE_CONCURRENCY, VISION_DPI, VISION_MODE

    doc = fitz.open(file_path)
    page_count = len(doc)
    parts = []
    for i, page in enumerate(doc, 1):
        text = page.get_text()
        if text.strip():
            parts.append(f"\n--- 第{i}页 ---\n{text}")
    doc.close()

    text = "\n".join(parts)

    if VISION_ENABLED and _pdf_needs_vision(text, page_count, VISION_MIN_TEXT_LENGTH):
        vision_text = parse_pdf_with_vision(
            file_path, dpi=VISION_DPI, concurrency=VISION_PAGE_CONCURRENCY, mode=VISION_MODE
        )
        if vision_text and len(vision_text.strip()) > len(text.strip()):
            return vision_text

    return text


def parse_docx(file_path: str) -> str:
    from docx import Document as DocxDocument
    from docx.oxml.ns import qn

    doc = DocxDocument(file_path)
    parts = []

    # 按文档顺序遍历 XML 元素，保持段落与表格的相对位置
    for child in doc.element.body:
        tag = child.tag
        if tag == qn("w:p"):
            # 段落
            text = _extract_paragraph_text(child)
            if text:
                parts.append(text)
        elif tag == qn("w:tbl"):
            # 表格 — 出现在文档中实际位置
            rows = _extract_table_rows(child)
            if rows:
                parts.append("[表格]\n" + "\n".join(rows))

    return "\n".join(parts)


def _extract_paragraph_text(p_elem) -> str:
    """从 w:p XML 元素提取文本"""
    from docx.oxml.ns import qn
    texts = []
    for t in p_elem.iter(qn("w:t")):
        if t.text:
            texts.append(t.text)
    return "".join(texts).strip()


def _extract_table_rows(tbl_elem) -> list[str]:
    """从 w:tbl XML 元素提取表格行"""
    from docx.oxml.ns import qn
    rows = []
    for tr in tbl_elem.iter(qn("w:tr")):
        cells = []
        for tc in tr.iter(qn("w:tc")):
            cell_texts = []
            for t in tc.iter(qn("w:t")):
                if t.text:
                    cell_texts.append(t.text)
            cells.append("".join(cell_texts).strip())
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def parse_xlsx(file_path: str) -> str:
    """解析 Excel，保留表格结构语义"""
    from openpyxl import load_workbook
    wb = load_workbook(file_path, read_only=True)
    parts = []
    for name in wb.sheetnames:
        ws = wb[name]
        parts.append(f"\n=== Sheet: {name} ===")
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        # 首行作为列头
        headers = [str(c) if c is not None else "" for c in rows[0]]
        parts.append("列头: " + " | ".join(headers))
        # 数据行：每行带上列头上下文
        for row in rows[1:]:
            cells = [str(c) if c is not None else "" for c in row]
            if not any(cells):
                continue
            # LLM 友好格式：列头: 值
            row_parts = [f"{headers[i]}: {cells[i]}" for i in range(min(len(headers), len(cells))) if cells[i]]
            if row_parts:
                parts.append("; ".join(row_parts))
    wb.close()
    return "\n".join(parts)


def parse_xlsx_structured(file_path: str) -> dict:
    """解析 Excel 为结构化数据，保留表头和数据行的完整结构"""
    from openpyxl import load_workbook
    wb = load_workbook(file_path, read_only=True)
    sheets = {}
    for name in wb.sheetnames:
        ws = wb[name]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        headers = [str(c) if c is not None else "" for c in rows[0]]
        data_rows = []
        for row in rows[1:]:
            cells = [str(c) if c is not None else "" for c in row]
            if any(cells):
                row_dict = {headers[i]: cells[i] for i in range(min(len(headers), len(cells)))}
                data_rows.append(row_dict)
        sheets[name] = {"headers": headers, "rows": data_rows, "row_count": len(data_rows)}
    wb.close()
    return sheets


def parse_pptx(file_path: str) -> str:
    from pptx import Presentation
    prs = Presentation(file_path)
    parts = []
    for i, slide in enumerate(prs.slides, 1):
        parts.append(f"\n=== 第{i}页 ===")
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                parts.append(shape.text)
    return "\n".join(parts)


# OFD 常用文本标签（含国标 OFD 和第三方扩展）
_OFD_TEXT_TAGS = {
    "TextCode", "Text", "Span", "Name", "Keyword",
    "Content", "Parameter", "Value", "Caption", "Title",
    "OfdText", "Label", "String", "Abbreviation",
    "Cell", "Row", "Header", "Footer",
}

# OFD 文本属性名 — 部分实现把文本存为属性值而非元素内容
_OFD_TEXT_ATTRS = {"Text", "Value", "Content", "String", "Caption",
                   "Name", "Keyword", "Title", "Label"}


def _extract_ofd_xml_text(xml_bytes: bytes, use_fallback: bool = True) -> str:
    """从 OFD XML 中提取文本。use_fallback 仅对页面内容文件启用"""

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return ""

    texts = []
    seen = set()

    def _add(value: str):
        v = value.strip()
        if v and len(v) >= 2 and v not in seen:
            seen.add(v)
            texts.append(v)

    seen_any = False

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]

        # 元素直接文本
        if elem.text and elem.text.strip():
            value = elem.text.strip()
            if tag in _OFD_TEXT_TAGS or (use_fallback and len(value) >= 2):
                _add(value)
                seen_any = True

        # 属性中的文本（部分 OFD 生成器把文字存为属性值）
        for attr in _OFD_TEXT_ATTRS:
            attr_val = elem.get(attr, "").strip()
            if attr_val and len(attr_val) >= 2:
                _add(attr_val)
                seen_any = True

        # tail 文本
        if elem.tail and elem.tail.strip():
            tail = elem.tail.strip()
            if use_fallback and len(tail) >= 2:
                _add(tail)
                seen_any = True

    # 兜底：全量属性盲提取
    if not seen_any and use_fallback:
        for elem in root.iter():
            for attr_val in elem.attrib.values():
                if attr_val and len(attr_val.strip()) >= 2:
                    _add(attr_val.strip())

    return "\n".join(texts)


def parse_ofd(file_path: str) -> str:
    with zipfile.ZipFile(file_path, "r") as zf:
        xml_names = sorted([n for n in zf.namelist() if n.lower().endswith(".xml")])
        parts = []
        for name in xml_names:
            xml_bytes = zf.read(name)
            # 页面内容文件启用兜底提取，元数据文件仅提取已知文本标签
            is_content = "/Pages/" in name or "/Page_" in name
            text = _extract_ofd_xml_text(xml_bytes, use_fallback=is_content)
            if text:
                parts.append(f"\n=== {name} ===\n{text}")
    return "\n".join(parts)


# ---- WPS 系列解析 (Kingsoft WPS Office) ----
# .wps / .et / .dps 本质是 ZIP 包内嵌 XML，与 OOXML 结构相似但略有差异

_WPS_OFFICE_FALLBACK = {
    ".wps": (parse_docx, ("word/document.xml", "word/header*.xml", "word/footer*.xml", "word/footnotes.xml", "word/endnotes.xml")),
    ".et":  (parse_xlsx, ("xl/sharedStrings.xml", "xl/worksheets/sheet*.xml")),
    ".dps": (parse_pptx, ("ppt/slides/slide*.xml", "ppt/notesSlides/notesSlide*.xml")),
}


def _extract_wps_zip_text(file_path: str, suffix: str) -> str:
    """从 WPS ZIP 包中提取文本：优先用关键 XML，然后全量 XML 兜底"""
    office_parser, key_patterns = _WPS_OFFICE_FALLBACK.get(suffix, (None, ()))
    parts = []

    with zipfile.ZipFile(file_path, "r") as zf:
        all_names = zf.namelist()

        # 1) 尝试对应 Office parser（兼容性好时直接返回）
        if office_parser:
            try:
                return office_parser(file_path)
            except Exception as e:
                logger.debug("office_parser fallback for %s: %s", file_path, e)

        # 2) 按关键 XML 文件提取
        for pattern in key_patterns:
            import fnmatch
            matched = sorted(n for n in all_names if fnmatch.fnmatch(n, pattern))
            for name in matched:
                try:
                    text = _extract_text_from_xml(zf.read(name))
                    if text.strip():
                        parts.append(f"\n=== {name} ===\n{text}")
                except Exception as e:
                    logger.debug("xml extract failed for %s in %s: %s", name, file_path, e)

        # 3) 兜底：提取所有 XML 文件
        if not parts:
            xml_files = sorted(n for n in all_names if n.lower().endswith(".xml"))
            for name in xml_files:
                try:
                    text = _extract_text_from_xml(zf.read(name))
                    if text.strip():
                        parts.append(f"\n=== {name} ===\n{text}")
                except Exception as e:
                    logger.debug("fallback xml extract failed for %s in %s: %s", name, file_path, e)

    return "\n".join(parts)


def parse_wps(file_path: str) -> str:
    return _extract_wps_zip_text(file_path, ".wps")


def parse_et(file_path: str) -> str:
    return _extract_wps_zip_text(file_path, ".et")


def parse_dps(file_path: str) -> str:
    return _extract_wps_zip_text(file_path, ".dps")


# 图片格式解析 — 通过 VLM 提取文字
def _parse_image(file_path: str) -> str:
    """用 VLM 提取图片中的文字内容"""
    from utils.vision import process_page_image
    from utils.llm_client import get_vision_llm
    from config import VISION_MODE

    path = Path(file_path)
    image_bytes = path.read_bytes()
    vision_llm = get_vision_llm()
    return process_page_image(image_bytes, 0, vision_llm, mode=VISION_MODE)


PARSERS = {
    ".txt": lambda p: Path(p).read_text(encoding="utf-8"),
    ".md": lambda p: Path(p).read_text(encoding="utf-8"),
    ".csv": lambda p: Path(p).read_text(encoding="utf-8"),
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".xlsx": parse_xlsx,
    ".pptx": parse_pptx,
    ".ofd": parse_ofd,
    ".wps": parse_wps,
    ".et": parse_et,
    ".dps": parse_dps,
    ".doc": parse_docx,
    ".jpg": _parse_image,
    ".jpeg": _parse_image,
    ".png": _parse_image,
    ".webp": _parse_image,
    ".bmp": _parse_image,
}


def parse_document(file_path: str) -> tuple[str | None, str]:
    """自动识别格式并解析，返回 (文本内容, 状态信息)"""
    path = Path(file_path)
    suffix = path.suffix.lower()
    parser = PARSERS.get(suffix)
    if parser is None:
        return None, f"不支持的格式: {suffix}"
    try:
        text = parser(file_path)
        return text, f"{suffix} 解析成功，{len(text)} 字符"
    except Exception as e:
        return None, f"解析失败: {e}"
