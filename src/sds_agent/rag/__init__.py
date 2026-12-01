"""Retrieval over the UN GHS Purple Book, so agents cite provisions instead of paraphrasing."""

from sds_agent.rag.chapters import HAZARD_CLASS_CHAPTERS, chapter_for_hazard_class
from sds_agent.rag.chunking import chunk_pdf, chunk_text_pages
from sds_agent.rag.index import (
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    INDEX_DIR,
    QDRANT_PATH,
    PurpleBookIndex,
    RagIndexError,
    build_index,
    index_stats,
    load_index,
    read_chunks,
)
from sds_agent.rag.models import Chunk, RetrievedChunk
from sds_agent.rag.retriever import Retriever, reciprocal_rank_fusion

__all__ = [
    "CHUNKS_PATH",
    "EMBEDDING_MODEL",
    "HAZARD_CLASS_CHAPTERS",
    "INDEX_DIR",
    "QDRANT_PATH",
    "Chunk",
    "PurpleBookIndex",
    "RagIndexError",
    "RetrievedChunk",
    "Retriever",
    "build_index",
    "chapter_for_hazard_class",
    "chunk_pdf",
    "chunk_text_pages",
    "index_stats",
    "load_index",
    "read_chunks",
    "reciprocal_rank_fusion",
]
