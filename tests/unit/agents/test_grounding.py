"""Grounding: which Annex 4 passage grounds each SDS section, and scoped hazard retrieval."""

import pytest

from sds_agent.agents.grounding import SECTION_QUERIES, Grounding, GroundingChunk
from sds_agent.rag.index import INDEX_DIR, PurpleBookIndex
from sds_agent.rag.models import Chunk

index_missing = not ((INDEX_DIR / "chunks.jsonl").exists() and (INDEX_DIR / "qdrant").exists())


def test_grounding_without_a_retriever_returns_nothing() -> None:
    """A machine that has never built the index still runs; it just cites less."""
    grounding = Grounding(retriever=None)
    assert grounding.annex_4_sections == {}
    assert grounding.annex_4_guidance(4) is None
    assert grounding.for_sections(None, (4, 5, 6)) == []  # type: ignore[arg-type]


def test_a_passage_renders_with_its_id_and_citation() -> None:
    """The prompt block is what the model cites from, so both must be in it."""
    block = GroundingChunk(
        chunk_id="A4.3.4",
        citation="UN GHS Rev.11 Annex 4 §A4.3.4, p. 415",
        section_id="A4.3.4",
        title="SECTION 4: First-aid measures",
        text="This section describes the initial care.",
    ).as_prompt_block()
    assert "[A4.3.4]" in block
    assert "cite as: UN GHS Rev.11 Annex 4 §A4.3.4, p. 415" in block
    assert "SECTION 4: First-aid measures" in block


def test_every_prose_section_has_a_retrieval_query() -> None:
    """A section with no query would silently get no hazard grounding."""
    assert set(SECTION_QUERIES) == {4, 5, 6, 7, 8, 10, 11, 12, 13}


def test_annex_4_ids_are_resolved_from_the_index_not_assumed() -> None:
    """A parent heading with no body of its own falls back to its first child.

    Annex 4's Sections 11, 12 and 13 are headings whose text lives entirely in numbered
    children, so the chunker drops them; the resolver must notice and take the child.
    """
    chunks = [
        _chunk("A4.3.4", "SECTION 4: First-aid measures"),
        _chunk("A4.3.11.1", ""),
        _chunk("A4.3.11.2", ""),
        _chunk("A4.3.11.10", ""),
    ]
    grounding = Grounding(retriever=_FixedRetriever(chunks))
    resolved = grounding.annex_4_sections
    assert resolved[4] == "A4.3.4", "the parent is preferred when it exists"
    assert resolved[11] == "A4.3.11.1", "numeric order, so .2 does not beat .10"
    assert 12 not in resolved, "nothing in the index grounds this section"


@pytest.mark.requires_index
@pytest.mark.skipif(index_missing, reason="data/index not built")
def test_the_real_index_grounds_every_section_an_agent_writes() -> None:
    """Each prose section resolves to an Annex 4 passage that is really in the document."""
    from sds_agent.rag.index import load_index
    from sds_agent.rag.retriever import Retriever

    retriever = Retriever(index=load_index())
    grounding = Grounding(retriever=retriever)
    resolved = grounding.annex_4_sections

    for section in SECTION_QUERIES:
        assert section in resolved, f"no Annex 4 id resolved for SDS section {section}"
        guidance = grounding.annex_4_guidance(section)
        assert guidance is not None
        assert guidance.section_id == resolved[section]
        assert guidance.citation.startswith("UN GHS Rev.11")


@pytest.mark.requires_index
@pytest.mark.skipif(index_missing, reason="data/index not built")
def test_hazard_passages_stay_in_the_hazard_s_own_chapter() -> None:
    """Scoped retrieval is the point: skin corrosion is answered from Chapter 3.2."""
    from sds_agent.models import HazardClass
    from sds_agent.rag.chapters import chapter_for_hazard_class
    from sds_agent.rag.index import load_index
    from sds_agent.rag.retriever import Retriever

    chapter = chapter_for_hazard_class(HazardClass.SKIN_CORROSION_IRRITATION)
    retriever = Retriever(index=load_index())
    results = retriever.search(SECTION_QUERIES[4], k=3, chapter=chapter)
    assert results
    assert {result.chunk.chapter for result in results} == {chapter}


def _chunk(section_id: str, title: str) -> Chunk:
    """One index chunk."""
    return Chunk(
        chunk_id=section_id,
        chapter="A4",
        section_id=section_id,
        section_title=title,
        page_start=415,
        page_end=415,
        text=f"{section_id} {title} body text",
        part="Annexes",
        annex=4,
    )


class _FixedRetriever:
    """A retriever over a fixed chunk list, with no vector store."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.index = PurpleBookIndex(chunks=chunks, client=None, collection_name="test")

    def get_section(self, section_id: str, annex: int | None = None) -> Chunk | None:
        """Exact lookup."""
        return next((c for c in self.index.chunks if c.section_id == section_id), None)

    def search(self, query: str, k: int = 5, chapter: str | None = None) -> list:
        """No vector search in this stand-in."""
        return []
