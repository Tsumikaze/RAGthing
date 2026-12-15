"""Read documents, chunk them, embed the chunks and store them.

Usage (from the repository root):
    python -m rag.ingest docs/
    python -m rag.ingest handbuch.pdf notizen.md
"""

import argparse
from pathlib import Path

from . import db, llm
from .chunking import chunk_text
from .config import settings

SUPPORTED = {".txt", ".md", ".pdf"}
BATCH = 32  # embed this many chunks per request


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def find_files(paths: list[str]) -> list[Path]:
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED)
        elif p.suffix.lower() in SUPPORTED:
            files.append(p)
        else:
            print(f"skipped (unsupported type): {p}")
    return files


def ingest(paths: list[str], embed=llm.embed, conn=None) -> int:
    conn = conn or db.connect()
    db.create_schema(conn)
    total = 0
    for path in find_files(paths):
        chunks = chunk_text(read_file(path), settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            print(f"empty, skipped: {path}")
            continue
        vectors = []
        for i in range(0, len(chunks), BATCH):
            vectors += embed(chunks[i : i + BATCH])
        db.replace_source(conn, path.as_posix(), chunks, vectors)
        print(f"{path}: {len(chunks)} chunks")
        total += len(chunks)
    print(f"done, {total} chunks stored")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Load documents into the vector store.")
    parser.add_argument("paths", nargs="+", help="files or folders (.txt, .md, .pdf)")
    ingest(parser.parse_args().paths)


if __name__ == "__main__":
    main()
