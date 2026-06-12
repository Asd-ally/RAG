"""Create a local backup archive for Lyric runtime state.

Backs up ChromaDB and conversations by default. Embedding cache can be included
explicitly with --include-cache. Secrets such as .env are intentionally omitted.
"""

from __future__ import annotations

import argparse
import zipfile
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DIRS = ("chroma_db", "conversations")
OPTIONAL_CACHE_DIRS = ("cache",)
EXCLUDED_NAMES = {"__pycache__", ".pytest_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def _iter_backup_files(include_cache: bool = False):
    names = list(DEFAULT_DIRS)
    if include_cache:
        names.extend(OPTIONAL_CACHE_DIRS)

    for name in names:
        base = ROOT / name
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if any(part in EXCLUDED_NAMES for part in rel.parts):
                continue
            if path.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            yield path, rel


def create_backup(output: Path | None = None, *, include_cache: bool = False, dry_run: bool = False) -> Path:
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = ROOT / "backups" / f"lyric-state-{stamp}.zip"
    output = output.resolve()

    files = list(_iter_backup_files(include_cache=include_cache))
    if dry_run:
        print(f"Would write: {output}")
        for _, rel in files:
            print(rel.as_posix())
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, rel in files:
            zf.write(path, rel.as_posix())
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Back up local Lyric runtime state.")
    parser.add_argument("-o", "--output", type=Path, help="target .zip path")
    parser.add_argument("--include-cache", action="store_true", help="include cache/ in the archive")
    parser.add_argument("--dry-run", action="store_true", help="print files without writing an archive")
    args = parser.parse_args()

    output = create_backup(args.output, include_cache=args.include_cache, dry_run=args.dry_run)
    if not args.dry_run:
        print(f"Backup written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
