"""Building and reloading an index, with a stand-in embedder so no model is downloaded."""

import math
from pathlib import Path

import pytest

from sds_agent.rag.index import (
    RagIndexError,
    build_index,
    index_stats,
    load_index,
    read_chunks,
    write_chunks,
    write_stats,
)
from sds_agent.rag.models import Chunk
from sds_agent.rag.retriever import Retriever
from tests.unit.rag.conftest import fake_embedder

DIMENSIONS = 384


def bag_of_words_embedder(texts: list[str]) -> list[list[float]]:
    """A deterministic hashing embedder, so vectors mean something without a model."""
    vectors: list[list[float]] = []
    for text in texts:
        vector = [0.0] * DIMENSIONS
        for word in text.lower().split():
            vector[hash(word) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        vectors.append([value / norm for value in vector])
    return vectors


def test_chunks_round_trip_through_jsonl(fixture_chunks: list[Chunk], tmp_path: Path) -> None:
    """Chunks persist to JSON lines and reload unchanged."""
    path = write_chunks(fixture_chunks, tmp_path / "chunks.jsonl")
    assert read_chunks(path) == fixture_chunks


def test_read_chunks_explains_a_missing_file(tmp_path: Path) -> None:
    """A missing chunk file says how to build it."""
    with pytest.raises(RagIndexError, match="build_rag_index"):
        read_chunks(tmp_path / "absent.jsonl")


def test_build_and_load_an_index(fixture_chunks: list[Chunk], tmp_path: Path) -> None:
    """A built index reloads, and its chunks and collection survive."""
    qdrant_path = tmp_path / "qdrant"
    chunks_path = tmp_path / "chunks.jsonl"
    built = build_index(
        fixture_chunks,
        qdrant_path=qdrant_path,
        chunks_path=chunks_path,
        collection_name="test",
        embed=bag_of_words_embedder,
    )
    assert len(built.chunks) == len(fixture_chunks)
    built.client.close()

    reloaded = load_index(qdrant_path=qdrant_path, chunks_path=chunks_path, collection_name="test")
    assert reloaded.chunks == fixture_chunks
    assert "3.2.3.3" in reloaded.by_section
    reloaded.client.close()


def test_search_over_a_built_index(fixture_chunks: list[Chunk], tmp_path: Path) -> None:
    """Dense search over a real Qdrant collection returns the matching section."""
    built = build_index(
        fixture_chunks,
        qdrant_path=tmp_path / "qdrant",
        chunks_path=tmp_path / "chunks.jsonl",
        collection_name="test",
        embed=bag_of_words_embedder,
    )
    retriever = Retriever(index=built, embed_query=lambda q: bag_of_words_embedder([q])[0])
    results = retriever.search("summation method applies M-factors", k=3, mode="dense")
    assert results
    assert results[0].chunk.section_id == "4.1.3.5"
    built.client.close()


def test_hybrid_search_over_a_built_index(fixture_chunks: list[Chunk], tmp_path: Path) -> None:
    """The fused ranking works end to end on a real collection."""
    built = build_index(
        fixture_chunks,
        qdrant_path=tmp_path / "qdrant",
        chunks_path=tmp_path / "chunks.jsonl",
        collection_name="test",
        embed=bag_of_words_embedder,
    )
    retriever = Retriever(index=built, embed_query=lambda q: bag_of_words_embedder([q])[0])
    results = retriever.search("additivity approach skin corrosion", k=3)
    assert results
    assert {r.chunk.section_id for r in results} & {"3.2.3.3", "Table 3.2.3"}
    built.client.close()


def test_building_without_chunks_is_refused(tmp_path: Path) -> None:
    """An empty index is a mistake, not an empty collection."""
    with pytest.raises(ValueError, match="no chunks"):
        build_index([], qdrant_path=tmp_path / "q", chunks_path=tmp_path / "c.jsonl")


def test_load_explains_a_missing_collection(fixture_chunks: list[Chunk], tmp_path: Path) -> None:
    """Chunks present but no vector store is reported clearly."""
    chunks_path = write_chunks(fixture_chunks, tmp_path / "chunks.jsonl")
    with pytest.raises(RagIndexError, match="not found"):
        load_index(qdrant_path=tmp_path / "never-built", chunks_path=chunks_path)


def test_index_stats_counts_by_part_and_table(fixture_chunks: list[Chunk]) -> None:
    """The stats report the counts the build script prints."""
    stats = index_stats(fixture_chunks)
    assert stats["chunks"] == len(fixture_chunks)
    assert stats["tables"] == 1
    assert stats["by_part"]["Annexes"] == 2
    assert stats["by_part"]["Chapter 3"] == 4
    assert stats["by_chapter"]["3.2"] == 2
    assert stats["avg_chars"] > 0
    assert stats["avg_tokens"] > 0


def test_stats_are_written(fixture_chunks: list[Chunk], tmp_path: Path) -> None:
    """Stats land next to the index as JSON."""
    import json

    path = write_stats(index_stats(fixture_chunks), tmp_path / "stats.json")
    assert json.loads(path.read_text())["chunks"] == len(fixture_chunks)


def test_fake_embedder_shape() -> None:
    """The stand-in embedder returns the model's dimensionality."""
    assert len(fake_embedder("anything")) == DIMENSIONS


def test_the_model_cache_lives_in_the_project(monkeypatch: pytest.MonkeyPatch) -> None:
    """fastembed's own default is the system temporary directory, which gets emptied.

    A machine whose index is intact would then need the network again to embed one query, so
    the download is kept under the git-ignored ``data/cache/`` beside the other large local
    sources. fastembed's own variable still wins, which is how a run is pointed at a shared
    or read-only copy.
    """
    from sds_agent.rag.index import CACHE_ENV_VAR, MODEL_CACHE_DIR, model_cache_dir

    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)
    assert MODEL_CACHE_DIR == Path("data/cache/models")
    assert model_cache_dir() == str(MODEL_CACHE_DIR)
    assert MODEL_CACHE_DIR.is_dir(), "asking for it creates it, so a download has somewhere to go"

    monkeypatch.setenv(CACHE_ENV_VAR, "/somewhere/else")
    assert model_cache_dir() == "/somewhere/else"
