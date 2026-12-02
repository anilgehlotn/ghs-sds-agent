"""Grounding: which Annex 4 passage grounds each SDS section, and scoped hazard retrieval."""

from pathlib import Path

import pytest

from sds_agent.agents import grounding as grounding_module
from sds_agent.agents.grounding import (
    SECTION_QUERIES,
    Grounding,
    GroundingChunk,
    default_grounding,
    reload_default_grounding,
)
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


# ------------------------------------------------------------------------------------------
# The default path: what a normal run gets, and what it says when it gets nothing
# ------------------------------------------------------------------------------------------
#
# ``default_grounding`` is imported at the top of this file, which binds the real function
# before the autouse fixture in ``tests/conftest.py`` replaces the module attribute. These
# tests are about that function itself, so they want the real one; everything else in the
# suite wants the stand-in.


def test_the_grounding_state_is_always_describable() -> None:
    """A sheet written with no passages reads like one written with fifty.

    So the state is not inferred from the output; it is recorded. Both answers are a sentence
    a reader can act on, and neither is silence.
    """
    assert Grounding(retriever=None).describe() == "none, index not built"
    assert Grounding(retriever=None, unavailable_reason="index unreadable").describe() == (
        "none, index unreadable"
    )
    grounding = Grounding(retriever=_retriever(_FIXTURE_CHUNKS))
    assert grounding.describe() == f"Purple Book index ({len(_FIXTURE_CHUNKS)} chunks)"
    assert grounding.available is True


def test_default_grounding_opens_the_built_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """The point of #45: the default is the index, not an empty Grounding.

    A fixture index, not the real one — CI has never built that, and a test that needed it
    would be testing a machine rather than the code.
    """
    index = _index(_FIXTURE_CHUNKS)
    monkeypatch.setattr("sds_agent.rag.index.load_index", lambda **_: index)
    monkeypatch.setattr(
        "sds_agent.rag.index._embedding_model", lambda model: _StubEmbedder(), raising=True
    )
    default_grounding.cache_clear()

    grounding = default_grounding()

    assert grounding.available is True
    assert grounding.chunk_count == len(_FIXTURE_CHUNKS)
    assert grounding.annex_4_sections[4] == "A4.3.4", "resolved from the index, not assumed"
    default_grounding.cache_clear()


def test_default_grounding_reports_an_index_that_was_never_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CI has no index, and a run there must finish and say grounding was off."""
    from sds_agent.rag.index import RagIndexError

    def missing(**_: object) -> None:
        """What ``load_index`` does with nothing to load."""
        raise RagIndexError("data/index/chunks.jsonl not found")

    monkeypatch.setattr("sds_agent.rag.index.load_index", missing)
    default_grounding.cache_clear()

    grounding = default_grounding()

    assert grounding.available is False
    assert grounding.describe() == "none, index not built"
    assert grounding.for_sections(None, (4, 5, 6)) == []  # type: ignore[arg-type]
    default_grounding.cache_clear()


def test_a_missing_embedding_model_degrades_exactly_like_a_missing_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading the index is local; embedding a query is a download.

    fastembed caches the model in the system temporary directory, so it can be gone on a
    machine whose index is intact, and the first query would then raise from inside an agent.
    The probe moves that failure to the start of the run and turns it into the same stated
    absence a missing index produces.
    """
    index = _index(_FIXTURE_CHUNKS)

    def no_model(model_name: str) -> object:
        """fastembed with no cached model and no network."""
        raise RuntimeError("Could not download model from HuggingFace")

    monkeypatch.setattr("sds_agent.rag.index.load_index", lambda **_: index)
    monkeypatch.setattr("sds_agent.rag.index._embedding_model", no_model)
    default_grounding.cache_clear()

    grounding = default_grounding()

    assert grounding.available is False
    assert grounding.describe().startswith("none, embedding model ")
    assert index.embedding_model in grounding.describe()
    assert "Could not download model" in grounding.describe()
    assert grounding.for_sections(None, (4, 5, 6)) == []  # type: ignore[arg-type]
    default_grounding.cache_clear()


def test_retrieval_failing_mid_run_leaves_the_run_ungrounded_not_broken(
    classification: object,
) -> None:
    """A query that raises after the run has started must not take the document with it."""
    grounding = Grounding(retriever=_FailingRetriever(_FIXTURE_CHUNKS))

    passages = grounding.for_sections(classification, (4, 5, 6))  # type: ignore[arg-type]

    assert all(chunk.section_id.startswith("A4.3") for chunk in passages), (
        "the Annex 4 guidance is an exact lookup and does not need the embedding model"
    )
    assert grounding.available is False
    assert grounding.describe().startswith("none, retrieval failed: RuntimeError")


def test_passages_reach_the_agent_when_there_is_an_index(classification: object) -> None:
    """The reproduction for #45, the other way round: a real agent, real retrieval, passages.

    Before #45 this count was zero on every run, because nothing ever built the retriever.
    """
    from sds_agent.agents.sections import EmergencyResponseAgent

    grounding = Grounding(retriever=_retriever(_FIXTURE_CHUNKS))
    chunks = grounding.for_sections(classification, EmergencyResponseAgent.owned_sections)  # type: ignore[arg-type]

    assert chunks, "an agent with no passages can cite nothing but statement codes"
    assert {chunk.chunk_id for chunk in chunks} <= {c.chunk_id for c in _FIXTURE_CHUNKS}
    assert any(chunk.section_id == "A4.3.4" for chunk in chunks), "Annex 4 guidance"
    assert any(chunk.chunk_id.startswith("3.") for chunk in chunks), "and the hazard's chapter"


def test_reloading_closes_the_store_it_replaces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Qdrant's on-disk mode locks the directory, so the old client has to go first.

    #14's server reloads grounding when the index appears after start-up. A reload that kept
    the old client until the new one succeeded would fail every time: the second open is
    refused while the first holds the lock. So the close happens before the load, and this
    test pins that order rather than only the fact that something was closed.
    """
    closed: list[str] = []
    opened: list[str] = []

    def index_with(label: str) -> PurpleBookIndex:
        """A fixture index whose client records being closed."""
        index = _index(_FIXTURE_CHUNKS)
        index.client.label = label  # type: ignore[attr-defined]
        index.client.close = lambda: closed.append(label)  # type: ignore[method-assign]
        return index

    first, second = index_with("first"), index_with("second")

    def load(**_: object) -> PurpleBookIndex:
        """Hand out the first index, then the second."""
        opened.append("load")
        return first if len(opened) == 1 else second

    monkeypatch.setattr("sds_agent.rag.index.load_index", load)
    monkeypatch.setattr("sds_agent.rag.index._embedding_model", lambda model: _StubEmbedder())
    # ``reload_default_grounding`` reaches the cached loader through the module, which the
    # suite-wide fixture in ``tests/conftest.py`` has replaced with the no-index answer. This
    # test is about that loader, so the real one is put back for its duration.
    monkeypatch.setattr(grounding_module, "default_grounding", default_grounding)
    default_grounding.cache_clear()

    before = default_grounding()
    assert before.retriever.index.client.label == "first"
    assert closed == [], "nothing is closed while it is still in use"

    after = reload_default_grounding()

    assert closed == ["first"], "the replaced store was closed"
    assert after.retriever.index.client.label == "second"
    assert opened == ["load", "load"], "and closed before the new one was opened"
    default_grounding.cache_clear()


def test_closing_grounding_that_has_none_is_harmless() -> None:
    """A server reloading an unavailable grounding must not need to know it is unavailable."""
    Grounding(retriever=None).close()


# ------------------------------------------------------------------------------------------
# A small index, standing in for the real one
# ------------------------------------------------------------------------------------------

_VECTOR = [0.0] * 384
"""The fake query vector. The stand-in vector store ignores it; BM25 does the ranking."""


def _body(section_id: str, chapter: str, title: str, text: str) -> Chunk:
    """One chunk of the book's body."""
    return Chunk(
        chunk_id=section_id,
        chapter=chapter,
        section_id=section_id,
        section_title=title,
        page_start=100,
        page_end=100,
        text=text,
        part="Chapter 3",
    )


_FIXTURE_CHUNKS: list[Chunk] = [
    _chunk("A4.3.4", "SECTION 4: First-aid measures"),
    _chunk("A4.3.5", "SECTION 5: Fire-fighting measures"),
    _chunk("A4.3.6", "SECTION 6: Accidental release measures"),
    _body(
        "3.2.3.3",
        "3.2",
        "Classification of mixtures when data are not available",
        "First aid after skin contact with a corrosive mixture requires immediate washing.",
    ),
    _body(
        "3.3.2.1",
        "3.3",
        "Definitions",
        "Serious eye damage after eye contact is tissue damage that is not reversible.",
    ),
    _body(
        "3.8.2.1",
        "3.8",
        "Classification criteria",
        "Inhalation of a vapour causing respiratory irritation is a single exposure effect.",
    ),
]
"""Enough of the book to ground Sections 4 to 6 for a skin, eye and inhalation hazard."""


class _FakeQdrant:
    """A stand-in vector store returning a fixed ranking, so no model is loaded."""

    def __init__(self, chunk_ids: list[str]) -> None:
        self.chunk_ids = chunk_ids

    def query_points(self, collection_name: str, query: object, limit: int, with_payload: bool):
        """The configured ranking, truncated to the limit."""
        from types import SimpleNamespace

        return SimpleNamespace(
            points=[
                SimpleNamespace(payload={"chunk_id": chunk_id})
                for chunk_id in self.chunk_ids[:limit]
            ]
        )


def _index(chunks: list[Chunk]) -> PurpleBookIndex:
    """A built index over the fixture chunks."""
    return PurpleBookIndex(
        chunks=chunks,
        client=_FakeQdrant([chunk.chunk_id for chunk in chunks]),
        collection_name="test",
    )


class _StubEmbedder:
    """Stands in for the loaded fastembed model, so no download is needed."""

    def embed(self, texts: list[str]) -> list:
        """One zero vector per text, as ndarray-alikes."""
        import numpy as np

        return [np.zeros(384) for _ in texts]


def _retriever(chunks: list[Chunk]):
    """The real retriever over the fixture index, with the embedding model stubbed out."""
    from sds_agent.rag.retriever import Retriever

    return Retriever(index=_index(chunks), embed_query=lambda query: _VECTOR)


class _FailingRetriever:
    """A retriever whose exact lookups work and whose searches raise.

    Which is what a machine with an index but no embedding model looks like once a run has
    already started.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        self.index = PurpleBookIndex(chunks=chunks, client=None, collection_name="test")

    def get_section(self, section_id: str, annex: int | None = None) -> Chunk | None:
        """Exact lookup, which needs no vectors."""
        return next((c for c in self.index.chunks if c.section_id == section_id), None)

    def search(self, query: str, k: int = 5, chapter: str | None = None) -> list:
        """What fastembed does with no cached model and no network."""
        raise RuntimeError("Could not download model from HuggingFace")


@pytest.fixture
def classification() -> object:
    """A real classification, so hazard scoping has real hazard classes to scope by."""
    import yaml

    from sds_agent.graph.nodes import snapshot_provider
    from sds_agent.models import Component, MixtureInput
    from sds_agent.rule_engine import build_mixture_classification, classify_hazards

    payload = yaml.safe_load(
        Path("eval/mixtures/m3_hydrochloric_acid_10.yaml").read_text(encoding="utf-8")
    )
    mixture = MixtureInput(components=[Component(**c) for c in payload["components"]])
    result = classify_hazards(mixture.components, snapshot_provider()(mixture))
    return build_mixture_classification(result)[0]
