"""Build and load the Purple Book index: embeddings in Qdrant, chunks on disk.

Everything runs locally. The embedding model is downloaded once by fastembed and cached under
``data/cache/models``; the vector store is an on-disk Qdrant collection. No API key, and
nothing here is needed at test time — the tests build tiny indexes of their own.
"""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from sds_agent.rag.models import Chunk

INDEX_DIR = Path("data/index")
QDRANT_PATH = INDEX_DIR / "qdrant"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
COLLECTION_NAME = "purple_book"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384

MODEL_CACHE_DIR = Path("data/cache/models")
"""Where fastembed keeps the models it downloads.

Its own default is a folder in the system temporary directory, which a reboot or a routine
cleanup empties — so a machine whose index is intact can lose the embedding model and need the
network again to embed a single query. Keeping it beside the other large local sources, under
the already git-ignored ``data/cache/``, makes the download survive as long as the index does.

``FASTEMBED_CACHE_PATH`` still wins when it is set, which is fastembed's own variable and the
way to point a run at a shared or read-only copy.
"""

CACHE_ENV_VAR = "FASTEMBED_CACHE_PATH"
"""fastembed's own cache-directory variable, respected rather than overridden."""


def model_cache_dir() -> str:
    """The directory fastembed should download and load its models from."""
    override = os.environ.get(CACHE_ENV_VAR)
    if override:
        return override
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return str(MODEL_CACHE_DIR)


def plain_text(chunk: Chunk) -> str:
    """A chunk's heading and text, which is what lexical search matches on."""
    return f"{chunk.section_id} {chunk.section_title} {chunk.text}".strip()


class RagIndexError(RuntimeError):
    """The index is missing or unreadable."""


@dataclass
class PurpleBookIndex:
    """A built index: the chunks and the Qdrant client holding their vectors."""

    chunks: list[Chunk]
    client: Any
    collection_name: str = COLLECTION_NAME
    embedding_model: str = EMBEDDING_MODEL

    @property
    def by_section(self) -> dict[str, Chunk]:
        """Chunks keyed by section id, for exact lookup without vector search."""
        mapping: dict[str, Chunk] = {}
        for chunk in self.chunks:
            mapping.setdefault(chunk.section_id, chunk)
        return mapping


def write_chunks(chunks: list[Chunk], path: Path | str = CHUNKS_PATH) -> Path:
    """Persist the chunks as JSON lines."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")
    return file_path


def read_chunks(path: Path | str = CHUNKS_PATH) -> list[Chunk]:
    """Load the persisted chunks."""
    file_path = Path(path)
    if not file_path.exists():
        raise RagIndexError(
            f"{file_path} not found. Build it with `uv run python scripts/build_rag_index.py`."
        )
    with file_path.open(encoding="utf-8") as handle:
        return [Chunk.model_validate_json(line) for line in handle if line.strip()]


@lru_cache(maxsize=4)
def _embedding_model(model_name: str) -> Any:
    """The loaded embedding model, kept for the life of the process.

    Loading it takes seconds, and a single query embedding goes through the same path as a
    whole index build, so without this an evaluation run spent most of its time reloading the
    same model.
    """
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name, cache_dir=model_cache_dir())


def embed_texts(texts: list[str], model_name: str = EMBEDDING_MODEL) -> list[list[float]]:
    """Embed texts locally with fastembed."""
    return [vector.tolist() for vector in _embedding_model(model_name).embed(texts)]


def _client(qdrant_path: Path | str) -> Any:
    from qdrant_client import QdrantClient

    path = Path(qdrant_path)
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def build_index(
    chunks: list[Chunk],
    *,
    qdrant_path: Path | str = QDRANT_PATH,
    chunks_path: Path | str = CHUNKS_PATH,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL,
    embed: Callable[[list[str]], list[list[float]]] | None = None,
) -> PurpleBookIndex:
    """Embed the chunks and write both the vector store and the chunk file.

    ``embed`` is injectable so a test can build a real on-disk index without downloading an
    embedding model; left unset, fastembed runs locally.
    """
    from qdrant_client import models as qmodels

    if not chunks:
        raise ValueError("no chunks to index")

    write_chunks(chunks, chunks_path)
    embedder = embed or (lambda texts: embed_texts(texts, model_name))
    vectors = embedder([chunk.text for chunk in chunks])
    client = _client(qdrant_path)
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(size=len(vectors[0]), distance=qmodels.Distance.COSINE),
    )
    client.upsert(
        collection_name=collection_name,
        points=[
            qmodels.PointStruct(
                id=index,
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "section_id": chunk.section_id,
                    "chapter": chunk.chapter,
                    "part": chunk.part,
                    "is_table": chunk.is_table,
                },
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ],
    )
    return PurpleBookIndex(
        chunks=chunks,
        client=client,
        collection_name=collection_name,
        embedding_model=model_name,
    )


def load_index(
    *,
    qdrant_path: Path | str = QDRANT_PATH,
    chunks_path: Path | str = CHUNKS_PATH,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL,
) -> PurpleBookIndex:
    """Open an index that was built earlier."""
    chunks = read_chunks(chunks_path)
    path = Path(qdrant_path)
    if not path.exists():
        raise RagIndexError(
            f"{path} not found. Build it with `uv run python scripts/build_rag_index.py`."
        )
    client = _client(path)
    if not client.collection_exists(collection_name):
        raise RagIndexError(f"{path}: no collection named {collection_name!r}")
    return PurpleBookIndex(
        chunks=chunks,
        client=client,
        collection_name=collection_name,
        embedding_model=model_name,
    )


def index_stats(chunks: list[Chunk]) -> dict[str, Any]:
    """Counts worth printing after a build."""
    by_part: dict[str, int] = {}
    by_chapter: dict[str, int] = {}
    for chunk in chunks:
        by_part[chunk.part] = by_part.get(chunk.part, 0) + 1
        by_chapter[chunk.chapter] = by_chapter.get(chunk.chapter, 0) + 1
    lengths = [len(chunk.text) for chunk in chunks]
    tokens = [chunk.token_estimate for chunk in chunks]
    return {
        "chunks": len(chunks),
        "tables": sum(1 for chunk in chunks if chunk.is_table),
        "by_part": dict(sorted(by_part.items())),
        "by_chapter": dict(sorted(by_chapter.items())),
        "pages_covered": len({page for chunk in chunks for page in (chunk.page_start,)}),
        "avg_chars": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "avg_tokens": round(sum(tokens) / len(tokens), 1) if tokens else 0,
        "max_tokens": max(tokens) if tokens else 0,
    }


def write_stats(stats: dict[str, Any], path: Path | str = INDEX_DIR / "stats.json") -> Path:
    """Persist the build stats next to the index."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return file_path
