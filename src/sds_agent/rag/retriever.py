"""Hybrid retrieval over the Purple Book: dense vectors and BM25, fused with RRF.

Dense search finds passages that mean the same thing in different words; BM25 finds the ones
that use the exact term, which matters for a document full of codes like ``H314`` and section
numbers. Reciprocal rank fusion combines them without needing the two score scales to be
comparable.

An exact section lookup never goes near either: asking for ``3.2.3.3`` returns that section.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

from sds_agent.rag.index import PurpleBookIndex, embed_texts, model_cache_dir, plain_text
from sds_agent.rag.models import Chunk, RetrievedChunk

RRF_K = 60
"""The rank-fusion constant from the original RRF paper; dampens the top ranks' dominance."""

DEFAULT_K = 5
CANDIDATE_MULTIPLIER = 4
"""How many candidates each retriever contributes before fusion."""

DECISION_LOGIC_PREFIX = "decision logic"
"""A flowchart's title. It repeats its whole chapter's vocabulary, so it matches almost any
question about that chapter without stating the provision the question asks for."""

DECISION_LOGIC_PENALTY = 0.75
"""How far a decision-logic flowchart's fused score is discounted.

Measured on the retrieval evaluation: it lifts hybrid recall@5 from 0.567 to 0.611 and MRR
from 0.577 to 0.584, by letting the provisions beneath a flowchart overtake it. A harder
discount of 0.5 scores the same, so the lighter one is used — the flowcharts are still worth
returning, just not ahead of the rule they point at.
"""

RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 20

Mode = Literal["dense", "bm25", "hybrid"]

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")


def tokenise(text: str) -> list[str]:
    """Split text for BM25, keeping dotted section numbers and H-codes whole."""
    return TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=2)
def _cross_encoder(model_name: str) -> Any:
    """The loaded cross-encoder, kept for the life of the process."""
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name, cache_dir=model_cache_dir())


def reciprocal_rank_fusion(ranked_lists: list[list[str]], *, k: int = RRF_K) -> dict[str, float]:
    """Fuse ranked id lists into one score per id.

    Each list contributes ``1 / (k + rank)``, so an item ranked well by both retrievers beats
    one ranked first by a single retriever and missed by the other.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, identifier in enumerate(ranked, start=1):
            scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (k + rank)
    return scores


@dataclass
class Retriever:
    """Searches one built index.

    ``embed_query`` is injectable so a test can search without loading an embedding model;
    left unset, queries are embedded locally with the index's own model.
    """

    index: PurpleBookIndex
    rrf_k: int = RRF_K
    decision_logic_penalty: float = DECISION_LOGIC_PENALTY
    """Multiplier applied to a decision-logic flowchart's fused score. 1.0 leaves it alone."""

    rerank: bool = False
    """Re-score the top candidates with a cross-encoder before returning them."""

    rerank_candidates: int = RERANK_CANDIDATES
    rerank_model: str = RERANK_MODEL
    embed_query: Callable[[str], list[float]] | None = field(default=None)
    rerank_scores: Callable[[str, list[str]], list[float]] | None = field(default=None)
    """Injectable cross-encoder, so a test can rerank without loading a model."""

    def _query_vector(self, query: str) -> list[float]:
        """Embed one query."""
        if self.embed_query is not None:
            return self.embed_query(query)
        return embed_texts([query], self.index.embedding_model)[0]

    def __post_init__(self) -> None:
        from rank_bm25 import BM25Okapi

        self._chunk_by_id: dict[str, Chunk] = {chunk.chunk_id: chunk for chunk in self.index.chunks}
        self._ids: list[str] = [chunk.chunk_id for chunk in self.index.chunks]
        self._position: dict[str, int] = {
            chunk.chunk_id: index for index, chunk in enumerate(self.index.chunks)
        }
        self._search_text: dict[str, str] = {
            chunk.chunk_id: plain_text(chunk) for chunk in self.index.chunks
        }
        corpus = [tokenise(self._search_text[chunk_id]) for chunk_id in self._ids]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    # ----------------------------------------------------------------------------------
    # Exact lookup
    # ----------------------------------------------------------------------------------

    def get_sections(self, section_id: str, *, annex: int | None = None) -> list[Chunk]:
        """**Every** chunk the index holds for one section id, in document order.

        One provision is often several chunks. A section longer than the chunk budget is split,
        and a table continued over a page break becomes one chunk per page, each carrying its
        own page range and so its own citation — ``Table 3.4.8`` is three chunks, on pages 189,
        190 and 191-195. All three are the same provision, and all three are citable.

        :meth:`get_section` picks one of them, which is what a reader asking "where is this
        section?" wants. Checking a citation is the other question — "is this a page this
        provision is printed on?" — and that one needs the whole list.

        The annexes renumber from scratch, so ``3.3.2`` exists both in Chapter 3.3 and inside
        Annex 9. Without ``annex`` the body section's chunks are returned, which is what asking
        for a bare number means; pass ``annex`` to reach the annex one.
        """
        wanted = " ".join(section_id.split()).casefold()
        matches = [chunk for chunk in self.index.chunks if chunk.section_id.casefold() == wanted]
        if annex is not None:
            return [chunk for chunk in matches if chunk.annex == annex]
        body = [chunk for chunk in matches if chunk.annex is None]
        return body or matches

    def get_section(self, section_id: str, *, annex: int | None = None) -> Chunk | None:
        """The chunk for one section id, matched exactly. No vector search.

        Where a provision is several chunks, this is the one that opens it; see
        :meth:`get_sections` for all of them.
        """
        matches = self.get_sections(section_id, annex=annex)
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        # A section number also appears alone inside decision-logic flowcharts, producing a
        # second chunk with the same id. The real provision is the one that sits in sequence:
        # its predecessor in the document is its numeric sibling or parent. The copy inside a
        # figure is preceded by whatever section the figure belongs to.
        in_sequence = [chunk for chunk in matches if self._follows_its_sibling(chunk)]
        return (in_sequence or matches)[0]

    def _follows_its_sibling(self, chunk: Chunk) -> bool:
        """True when the chunk before this one shares its parent section number."""
        position = self._position.get(chunk.chunk_id)
        if position is None or position == 0:
            return False
        parent = chunk.section_id.rpartition(".")[0]
        if not parent:
            return False
        return self.index.chunks[position - 1].section_id.startswith(parent)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        """One chunk by its id."""
        return self._chunk_by_id.get(chunk_id)

    # ----------------------------------------------------------------------------------
    # Search
    # ----------------------------------------------------------------------------------

    def _allowed(self, chapter: str | None, part: str | None) -> set[str] | None:
        """The chunk ids a metadata filter permits, or None when unfiltered."""
        if chapter is None and part is None:
            return None
        allowed = set()
        for chunk in self.index.chunks:
            if chapter is not None and chunk.chapter.casefold() != chapter.casefold():
                continue
            if part is not None and chunk.part.casefold() != part.casefold():
                continue
            allowed.add(chunk.chunk_id)
        return allowed

    def _dense_ranked(self, query: str, limit: int, allowed: set[str] | None) -> list[str]:
        """Dense candidate ids, best first."""
        vector = self._query_vector(query)
        results: Any = self.index.client.query_points(
            collection_name=self.index.collection_name,
            query=vector,
            limit=max(limit, 1),
            with_payload=True,
        )
        ranked: list[str] = []
        for point in results.points:
            payload = point.payload or {}
            chunk_id = str(payload.get("chunk_id", ""))
            if not chunk_id or (allowed is not None and chunk_id not in allowed):
                continue
            ranked.append(chunk_id)
        return ranked

    def _bm25_ranked(self, query: str, limit: int, allowed: set[str] | None) -> list[str]:
        """BM25 candidate ids, best first."""
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenise(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        ranked: list[str] = []
        for position in order:
            if scores[position] <= 0:
                continue
            chunk_id = self._ids[position]
            if allowed is not None and chunk_id not in allowed:
                continue
            ranked.append(chunk_id)
            if len(ranked) >= limit:
                break
        return ranked

    def _weight(self, chunk_id: str) -> float:
        """How much a chunk's fused score is trusted, by what kind of passage it is."""
        chunk = self._chunk_by_id.get(chunk_id)
        if chunk is None:
            return 1.0
        if chunk.section_title.casefold().startswith(DECISION_LOGIC_PREFIX):
            return self.decision_logic_penalty
        return 1.0

    def _reranked(self, query: str, ordered: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Re-score the best candidates with a cross-encoder, keeping the rest behind them.

        The cross-encoder reads the query and the passage together, so it can judge whether a
        passage answers the question rather than only whether it is about the same subject.
        It is far too slow to run over the whole book, hence only the fused top candidates.
        """
        head = ordered[: self.rerank_candidates]
        if not head:
            return ordered
        texts = [self._search_text.get(chunk_id, "") for chunk_id, _ in head]
        scores = self._cross_encoder_scores(query, texts)
        if len(scores) != len(head):
            return ordered
        rescored = sorted(
            ((chunk_id, float(score)) for (chunk_id, _), score in zip(head, scores, strict=True)),
            key=lambda item: (-item[1], item[0]),
        )
        return [*rescored, *ordered[self.rerank_candidates :]]

    def _cross_encoder_scores(self, query: str, texts: list[str]) -> list[float]:
        """Cross-encoder relevance scores for one query against several passages."""
        if self.rerank_scores is not None:
            return list(self.rerank_scores(query, texts))
        return [float(score) for score in _cross_encoder(self.rerank_model).rerank(query, texts)]

    def search(
        self,
        query: str,
        k: int = DEFAULT_K,
        chapter: str | None = None,
        *,
        part: str | None = None,
        mode: Mode = "hybrid",
    ) -> list[RetrievedChunk]:
        """Retrieve the k best passages for a query.

        ``mode`` selects dense-only, BM25-only or the fused ranking, which the retrieval
        evaluation uses to compare the three.
        """
        if not query.strip() or k <= 0:
            return []
        allowed = self._allowed(chapter, part)
        candidates = max(k * CANDIDATE_MULTIPLIER, k)

        if mode == "dense":
            ranked = self._dense_ranked(query, candidates, allowed)
            scored = {chunk_id: 1.0 / rank for rank, chunk_id in enumerate(ranked, start=1)}
        elif mode == "bm25":
            ranked = self._bm25_ranked(query, candidates, allowed)
            scored = {chunk_id: 1.0 / rank for rank, chunk_id in enumerate(ranked, start=1)}
        else:
            dense = self._dense_ranked(query, candidates, allowed)
            lexical = self._bm25_ranked(query, candidates, allowed)
            scored = reciprocal_rank_fusion([dense, lexical], k=self.rrf_k)

        if self.decision_logic_penalty != 1.0:
            scored = {
                chunk_id: score * self._weight(chunk_id) for chunk_id, score in scored.items()
            }
        ordered = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
        if self.rerank:
            ordered = self._reranked(query, ordered)
        results: list[RetrievedChunk] = []
        for rank, (chunk_id, score) in enumerate(ordered[:k], start=1):
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            results.append(RetrievedChunk(chunk=chunk, score=score, rank=rank, retriever=mode))
        return results
