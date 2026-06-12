"""文档摄入 CLI — 将文档导入向量数据库"""

import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CHROMA_PERSIST_DIR, CHUNK_SIZE, COLLECTION_DOCUMENTS
from utils import parse_document, clean_text, chunk_text
from core import create_vectorstore_from_texts, load_vectorstore


def ingest_file(file_path: str, persist_dir: str = CHROMA_PERSIST_DIR) -> int:
    """摄入单个文件，返回摄入的文本块数"""
    text, status = parse_document(file_path)
    if text is None:
        print(f"  [跳过] {Path(file_path).name}: {status}")
        return 0

    cleaned = clean_text(text)
    chunks = chunk_text(cleaned, doc_type=Path(file_path).suffix)
    if not chunks:
        print(f"  [跳过] {Path(file_path).name}: 无可提取文本")
        return 0

    source = Path(file_path).name
    metadatas = [{"source": source, "type": Path(file_path).suffix, "chunk_size": CHUNK_SIZE} for _ in chunks]
    create_vectorstore_from_texts(chunks, metadatas, persist_dir, collection_name=COLLECTION_DOCUMENTS)
    print(f"  [OK] {source}: {status} → {len(chunks)} 块")
    return len(chunks)


def ingest_directory(dir_path: str, persist_dir: str = CHROMA_PERSIST_DIR) -> int:
    """摄入目录下所有支持的文件"""
    supported = {".txt", ".md", ".pdf", ".docx", ".xlsx", ".pptx", ".ofd", ".csv", ".wps", ".et", ".dps", ".doc", ".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    path = Path(dir_path)
    files = [f for f in path.iterdir() if f.is_file() and f.suffix.lower() in supported]

    if not files:
        print(f"目录 '{dir_path}' 中没有支持的文件")
        return 0

    total = 0
    print(f"摄入目录: {dir_path} ({len(files)} 个文件)")
    for f in sorted(files):
        total += ingest_file(str(f), persist_dir)
    return total


def main():
    if len(sys.argv) < 2:
        print("用法:")
        print("  python ingest.py <文件或目录路径> [文件或目录路径 ...]")
        print("  python ingest.py --stats         查看向量库统计")
        print("  python ingest.py --clear          清空向量库")
        return

    if sys.argv[1] == "--stats":
        from core.kb_manager import get_kb_stats
        stats = get_kb_stats()
        if stats["total_chunks"] == 0:
            print("向量库不存在或为空")
        else:
            print(f"向量库: {CHROMA_PERSIST_DIR}")
            print(f"总块数: {stats['total_chunks']}")
            for f in stats["files"]:
                print(f"  {f['name']}: {f['chunks']} 块")
            if stats.get("faq_count"):
                print(f"FAQ: {stats['faq_count']} 条")
        return

    if sys.argv[1] == "--clear":
        import shutil
        if Path(CHROMA_PERSIST_DIR).exists():
            shutil.rmtree(CHROMA_PERSIST_DIR)
            print("向量库已清空")
        else:
            print("向量库不存在，无需清空")
        return

    total = 0
    for target in sys.argv[1:]:
        p = Path(target)
        if not p.exists():
            print(f"[!] 路径不存在: {target}")
            continue
        if p.is_file():
            total += ingest_file(str(p))
        elif p.is_dir():
            total += ingest_directory(str(p))

    print(f"\n完成: 共摄入 {total} 个文本块")
    vs = load_vectorstore()
    if vs:
        print(f"向量库总块数: {vs._collection.count()}")


if __name__ == "__main__":
    main()
