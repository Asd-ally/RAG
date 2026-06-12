"""OFD 解析调试脚本 — 打印抽取的完整文本，用于对比原文"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if len(sys.argv) < 2:
    print("用法: python debug_ofd.py <ofd文件路径> [关键词1] [关键词2] ...")
    print("示例: python debug_ofd.py test.ofd 核心标准 语义信息 相似度比对")
    sys.exit(1)

from utils.document_parser import parse_ofd

file_path = sys.argv[1]
keywords = sys.argv[2:]

text = parse_ofd(file_path)
print(f"=== 解析结果: {len(text)} 字符 ===")

if keywords:
    print(f"\n=== 关键词搜索 ===")
    for kw in keywords:
        idx = text.find(kw)
        if idx >= 0:
            snippet = text[max(0, idx - 30):idx + len(kw) + 30]
            print(f'  [FOUND]  "{kw}" → "...{snippet}..."')
        else:
            print(f'  [MISSING] "{kw}"')

print(f"\n=== 完整文本 ===")
print(text[:10000] if len(text) > 10000 else text)
