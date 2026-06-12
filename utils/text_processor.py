"""文本清洗与分块 — 段落感知语义分块 + 递归回退"""

import re
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_MODE, SEMANTIC_MIN_CHUNK, SEMANTIC_PERCENTILE

# 中文句子分隔
_SENTENCE_RE = re.compile(r"(?<=[。！？；\n])\s*")
_INLINE_BREAK_RE = re.compile(r"(?<=[，：、])\s*")

# 结构化边界：页码标记、章/节标题
_STRUCTURAL_RE = re.compile(
    r"(?:^|---\s*)(?:第\d+[页章节]|第[一二三四五六七八九十百千]+[章节])",
    re.MULTILINE,
)

_OCR_PAGE_HEADER_PATTERNS = [
    re.compile(r"\b普通\s*\d{1,4}\s*心理学\b"),
    re.compile(r"感第\s*\d{1,4}\s*(?:IL|三|當)?\s*觉\|章"),
    re.compile(r"第[一二三四五六七八九十百千\d]+章\s*感\S?\s*\d{1,4}\s*觉"),
]

_OCR_FIXES = {
    "國限": "阈限",
    "國限值": "阈限值",
    "眼晴": "眼睛",
    "感當": "感觉",
    "感 觉": "感觉",
    "适 应": "适应",
    "心 理 学": "心理学",
}


def clean_text(raw: str) -> str:
    """去噪、合并断行、压缩空白、简单去重"""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[​‌‍﻿]", "", text)
    text = re.sub(r"[ \t]+", " ", text)

    lines = [line.strip() for line in text.split("\n")]
    cleaned, seen = [], set()
    for line in lines:
        if not line:
            cleaned.append("")
            continue
        if len(line) <= 1 and line not in {"。", "，", ".", ","}:
            continue
        if line in seen and len(line) > 8:
            continue
        seen.add(line)
        cleaned.append(line)

    text = "\n".join(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def clean_ocr_text(raw: str) -> str:
    """Clean common OCR artifacts from scanned textbook chunks."""
    text = clean_text(raw)
    if not text:
        return ""

    for wrong, fixed in _OCR_FIXES.items():
        text = text.replace(wrong, fixed)

    for pattern in _OCR_PAGE_HEADER_PATTERNS:
        text = pattern.sub(" ", text)

    text = re.sub(r"\b\d{1,4}\s+(?=第[一二三四五六七八九十百千\d]+[章节])", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_sentences(text: str) -> list[str]:
    """将中文文本按语义边界拆分为句子列表"""
    raw = _SENTENCE_RE.split(text)
    sentences = [s.strip() for s in raw if s.strip()]
    if not sentences:
        return [text] if text.strip() else []
    # 过长的句子在次级标点处再切一刀
    result = []
    for s in sentences:
        if len(s) > 200:
            parts = _INLINE_BREAK_RE.split(s)
            result.extend(p.strip() for p in parts if p.strip())
        else:
            result.append(s)
    return result


def _is_structural_boundary(sentence: str) -> bool:
    """检测句子是否为结构化边界标记（页码、章/节标题等）"""
    return bool(_STRUCTURAL_RE.match(sentence))


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def _split_long_paragraph(para: str, embeddings, max_size: int, percentile: int) -> list[str]:
    """对超长段落按句子边界 + 语义相似度拆分，不切断逻辑单元"""
    sentences = _split_sentences(para)
    if len(sentences) <= 1:
        # 单句过长时在次级标点处切分
        if len(para) > max_size:
            # 尝试在标点处切分
            result = []
            remaining = para
            while len(remaining) > max_size:
                split_pos = -1
                for sep in ["\n\n", "\n", "。", "；", "！", "？", "，"]:
                    split_pos = remaining.rfind(sep, 0, max_size)
                    if split_pos != -1:
                        split_pos += 1
                        break
                if split_pos == -1:
                    split_pos = max_size
                result.append(remaining[:split_pos].strip())
                remaining = remaining[split_pos:].strip()
            if remaining:
                result.append(remaining)
            return result
        return [para]

    # 多句段落：基于语义相似度找断点
    sent_embeddings = embeddings.embed_documents(sentences)
    similarities = [_cosine_similarity(np.array(sent_embeddings[i]),
                                       np.array(sent_embeddings[i + 1]))
                    for i in range(len(sent_embeddings) - 1)]

    threshold = np.percentile(similarities, max(0, 100 - percentile)) if similarities else 0
    breakpoints = [i + 1 for i, s in enumerate(similarities) if s < threshold]

    # 按断点合并句子为块
    chunks = []
    start = 0
    for bp in breakpoints + [len(sentences)]:
        chunk = "".join(sentences[start:bp]).strip()
        if chunk:
            chunks.append(chunk)
            start = bp

    # 合并过短块 + 拆分过长块
    merged = []
    for chunk in chunks:
        if merged and len(chunk) < max_size * 0.3:
            merged[-1] = merged[-1] + "\n" + chunk
        else:
            merged.append(chunk)

    final = []
    for chunk in merged:
        if len(chunk) <= max_size * 1.3:
            final.append(chunk)
        else:
            # 超长块在句子边界切分
            while len(chunk) > max_size:
                split_pos = -1
                for sep in ["\n\n", "\n", "。", "；", "！", "？", "，"]:
                    split_pos = chunk.rfind(sep, 0, max_size)
                    if split_pos != -1:
                        split_pos += 1
                        break
                if split_pos == -1:
                    split_pos = max_size
                final.append(chunk[:split_pos].strip())
                chunk = chunk[split_pos:].strip()
            if chunk:
                final.append(chunk)
    return final


def chunk_text_semantic(text: str, embeddings,
                        min_size: int = SEMANTIC_MIN_CHUNK,
                        max_size: int = CHUNK_SIZE,
                        percentile: int = SEMANTIC_PERCENTILE) -> list[str]:
    """段落优先的语义分块

    策略：段落是天然的语义边界，优先保持段落完整。
    1. 按段落（\\n\\n）拆分文本
    2. 结构化标记（页码、章标题）归入后续段落
    3. 短段落合并至相邻段落（不超过 max_size），但不跨章/页合并
    4. 超长段落按句子边界 + 语义相似度拆分
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    def _is_structural_para(para: str) -> bool:
        lines = para.split("\n")
        return any(_is_structural_boundary(line.strip()) for line in lines)

    def _starts_with_structural(para: str) -> bool:
        first_line = para.split("\n")[0].strip()
        return _is_structural_boundary(first_line)

    # 第一遍：结构化段落归入下一个内容段落
    joined = []
    i = 0
    while i < len(paragraphs):
        para = paragraphs[i]
        if _is_structural_para(para) and i + 1 < len(paragraphs):
            joined.append(para + "\n\n" + paragraphs[i + 1])
            i += 2
        else:
            joined.append(para)
            i += 1

    # 第二遍：短段落合并，不超过 max_size，不跨结构边界
    merged = []  # list of str
    for para in joined:
        if not merged:
            merged.append(para)
            continue
        # 结构边界（章/页标题）不向前合并，开启新块
        if _starts_with_structural(para):
            # 仅当前块为孤立短标题（单行，无内嵌段落边界）时才向后合并
            if len(merged[-1]) < min_size and "\n" not in merged[-1]:
                merged[-1] = merged[-1] + "\n\n" + para
            else:
                merged.append(para)
            continue
        combined = merged[-1] + "\n\n" + para
        if len(combined) <= max_size:
            merged[-1] = combined
        else:
            merged.append(para)

    # 第三遍：超长段落按句子边界拆分
    result = []
    for para_group in merged:
        if len(para_group) <= max_size * 1.3:
            result.append(para_group)
        else:
            result.extend(_split_long_paragraph(para_group, embeddings, max_size, percentile))

    return result


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP,
               mode: str = CHUNK_MODE, embeddings=None, doc_type: str | None = None) -> list[str]:
    """将文本切分为适合 RAG 的块，支持按文档类型分发策略

    - semantic: 段落感知语义分块，优先在段落/句子边界切分
    - recursive: LangChain 递归分块，chunk_overlap 确保上下文衔接
    - faq: FAQ Q&A 对完整保留
    - clause: 合同/规范文件按条款号切分
    - table: 表格行带上下文保留

    doc_type 参数根据文档后缀或 metadata 自动推断：
      .faq → faq    .pdf/.docx(合同) → clause    .xlsx/.csv → table    其他 → semantic/recursive
    """
    strategy = _resolve_strategy(mode, doc_type)

    if strategy == "faq":
        return _chunk_faq(text)
    elif strategy == "clause":
        return _chunk_by_clause(text, chunk_size)
    elif strategy == "table":
        return _chunk_table_rows(text, chunk_size)
    elif strategy == "semantic":
        if embeddings is None:
            from .embeddings_client import get_embeddings
            embeddings = get_embeddings()
        try:
            return chunk_text_semantic(text, embeddings)
        except Exception:
            pass  # 回退到递归分块

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n=== 第", "\n=== Sheet:", "\n---",
            "\n\n", "\n",
            "。", "！", "？", "；",
            "，", " ", "",
        ],
    )
    return splitter.split_text(text)


def _resolve_strategy(mode: str, doc_type: str | None) -> str:
    """根据 doc_type 解析切分策略"""
    if doc_type:
        dt = doc_type.lower().lstrip(".")
        if dt == "faq":
            return "faq"
        if dt in ("xlsx", "csv", "et"):
            return "table"
    return mode  # semantic / recursive


def _chunk_faq(text: str) -> list[str]:
    """FAQ 切分：保持 Q&A 对完整，按「问：... 答：...」模式拆分"""
    import re
    # 匹配 Q&A 对模式
    qa_pattern = re.compile(r"(?:问[：:]|Q[：:]\s*)", re.IGNORECASE)
    parts = qa_pattern.split(text)
    if len(parts) <= 1:
        return [text]
    chunks = []
    for i, part in enumerate(parts[1:], 1):
        chunk = f"问：{part.strip()}"
        chunks.append(chunk)
    return chunks or [text]


def _chunk_by_clause(text: str, max_size: int) -> list[str]:
    """按条款号切分：匹配「第X条」「第X章」「Article X」「Section X」等"""
    import re
    clause_pattern = re.compile(
        r"(?:^|\n)(?=(?:第[一二三四五六七八九十百千\d]+[条款章节])|(?:Article\s+\d)|(?:Section\s+\d))",
        re.IGNORECASE,
    )
    parts = clause_pattern.split(text)
    if len(parts) <= 1:
        # 回退到语义分块
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_size, chunk_overlap=50,
            separators=["\n\n", "\n", "。", "！", "？", "；"],
        )
        return splitter.split_text(text)

    chunks = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_size * 1.5:
            chunks.append(part)
        else:
            # 超长条款再按段落拆分
            paragraphs = [p.strip() for p in part.split("\n\n") if p.strip()]
            current = ""
            for p in paragraphs:
                if len(current) + len(p) <= max_size:
                    current = (current + "\n\n" + p).strip()
                else:
                    if current:
                        chunks.append(current)
                    current = p
            if current:
                chunks.append(current)
    return chunks or [text]


def _chunk_table_rows(text: str, max_size: int) -> list[str]:
    """表格切分：每行数据保留 Sheet 名和列头上下文"""
    import re
    lines = text.split("\n")
    chunks = []
    current_sheet = ""
    headers = ""

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Sheet 标记
        sheet_match = re.match(r"=== Sheet:\s*(.+) ===", line)
        if sheet_match:
            current_sheet = sheet_match.group(1).strip()
            continue
        # 首行作为列头
        if not headers and "|" in line:
            headers = line
            chunks.append(f"[Sheet: {current_sheet}] 列头: {headers}")
            continue
        # 数据行
        if "|" in line:
            ctx = f"[Sheet: {current_sheet}] {line}"
            chunks.append(ctx)
        elif len(line) > 20:
            chunks.append(line)

    return chunks or [text]


def get_doc_type_from_suffix(suffix: str) -> str | None:
    """根据文件后缀推断文档类型，用于分块策略分发"""
    mapping = {
        ".faq": "faq",
        ".xlsx": "table",
        ".csv": "table",
        ".et": "table",
    }
    return mapping.get(suffix.lower())
