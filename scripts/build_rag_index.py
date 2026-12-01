#!/usr/bin/env python3
"""Chunk the Purple Book and build the retrieval index.

Expects the PDF at ``data/cache/ghs_rev11_en.pdf`` — see
``scripts/download_purple_book.py`` for how to get it. Everything else is local: fastembed
downloads the embedding model once and caches it, and the vector store is an on-disk Qdrant
collection under ``data/index/``. Neither the PDF nor the index is committed.

Usage::

    uv run python scripts/build_rag_index.py
    uv run python scripts/build_rag_index.py --chunk-only   # parse and report, no embeddings
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sds_agent.rag.chunking import chunk_pdf  # noqa: E402
from sds_agent.rag.index import (  # noqa: E402
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    QDRANT_PATH,
    build_index,
    index_stats,
    write_chunks,
    write_stats,
)

PDF_PATH = Path("data/cache/ghs_rev11_en.pdf")
MANIFEST_PATH = Path("data/cache/purple_book_manifest.json")
EXAMPLE_SECTIONS = (
    "3.2.3.3",
    "3.1.3.6",
    "3.2.3.3.4",
    "Table 3.2.3",
    "A3.2.1.1",
)


def print_stats(stats: dict[str, object]) -> None:
    """Print the chunk statistics."""
    print("\n=== chunk stats ===")
    print(f"total chunks : {stats['chunks']}")
    print(f"table chunks : {stats['tables']}")
    print(f"avg chars    : {stats['avg_chars']}")
    print(f"avg tokens   : {stats['avg_tokens']} (max {stats['max_tokens']})")
    print("\nchunks per part:")
    for part, count in (stats["by_part"] or {}).items():  # type: ignore[union-attr]
        print(f"  {part:16} {count}")


def print_examples(chunks: list, wanted: tuple[str, ...] = EXAMPLE_SECTIONS) -> None:
    """Print a few named sections so the parse can be eyeballed."""
    by_section: dict[str, object] = {}
    for chunk in chunks:
        by_section.setdefault(chunk.section_id, chunk)
    print("\n=== example chunks ===")
    shown = 0
    for section_id in wanted:
        chunk = by_section.get(section_id)
        if chunk is None:
            print(f"\n[{section_id}] NOT FOUND in the parsed document")
            continue
        shown += 1
        text = " ".join(chunk.text.split())
        print(f"\n[{chunk.section_id}] {chunk.section_title!r}")
        print(f"   pages {chunk.pages} | table={chunk.is_table} | {chunk.citation}")
        print(f"   {text[:200]}")
    if shown == 0:
        print("\nnone of the example sections were found; check the chunking patterns")


def main(argv: list[str] | None = None) -> int:
    """Chunk, embed and index."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF_PATH)
    parser.add_argument("--chunk-only", action="store_true", help="skip embedding and indexing")
    parser.add_argument("--model", default=EMBEDDING_MODEL)
    args = parser.parse_args(argv)

    if not args.pdf.exists():
        print(
            f"ERROR: {args.pdf} not found.\n\n"
            "Get the Purple Book first:\n"
            "    uv run python scripts/download_purple_book.py\n"
            "which explains how to save it manually if UNECE refuses the download.\n\n"
            "Nothing was written.",
            file=sys.stderr,
        )
        return 2

    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        print("source:")
        for key in ("file_name", "source_url", "sha256", "page_count"):
            print(f"  {key:12} {manifest.get(key)}")

    print(f"\nchunking {args.pdf} ...")
    chunks = chunk_pdf(args.pdf)
    if not chunks:
        print(
            "ERROR: no chunks were produced; the parse found no numbered sections.", file=sys.stderr
        )
        return 1

    stats = index_stats(chunks)
    print_stats(stats)
    print_examples(chunks)

    if args.chunk_only:
        write_chunks(chunks)
        write_stats(stats)
        print(f"\n--chunk-only: wrote {CHUNKS_PATH}, no embeddings built")
        return 0

    print(f"\nembedding {len(chunks)} chunks with {args.model} ...")
    build_index(chunks, model_name=args.model)
    write_stats(stats)
    print(f"index built at {QDRANT_PATH}")
    print(f"chunks written to {CHUNKS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
