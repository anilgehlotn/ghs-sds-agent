"""Retrieval: exact lookup, metadata filters and rank fusion, on a tiny fixture index."""

from pathlib import Path

import pytest

from sds_agent.rag.index import INDEX_DIR, PurpleBookIndex
from sds_agent.rag.models import Chunk
from sds_agent.rag.retriever import (
    DECISION_LOGIC_PENALTY,
    RRF_K,
    Retriever,
    reciprocal_rank_fusion,
    tokenise,
)
from tests.unit.rag.conftest import FakeQdrantClient, fake_embedder

# --------------------------------------------------------------------------------------
# Exact lookup
# --------------------------------------------------------------------------------------


def test_get_section_is_exact(fake_index: PurpleBookIndex) -> None:
    """A section id returns that section, with no vector search."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    found = retriever.get_section("3.2.3.3")
    assert found is not None
    assert found.section_id == "3.2.3.3"
    assert fake_index.client.queries == []


def test_get_section_handles_tables_and_whitespace(fake_index: PurpleBookIndex) -> None:
    """Table ids match despite spacing and case."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    assert retriever.get_section("table 3.2.3") is not None
    assert retriever.get_section("Table  3.2.3") is not None


def test_get_section_misses_cleanly(fake_index: PurpleBookIndex) -> None:
    """An unknown section returns None rather than a near match."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    assert retriever.get_section("9.9.9") is None
    assert retriever.get_section("3.2.3") is None


def test_get_chunk_by_id(fake_index: PurpleBookIndex) -> None:
    """Chunks are addressable by their own id."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    assert retriever.get_chunk("3.1.3.6") is not None
    assert retriever.get_chunk("nope") is None


# --------------------------------------------------------------------------------------
# Search modes and filters
# --------------------------------------------------------------------------------------


def test_bm25_finds_the_exact_term(fake_index: PurpleBookIndex) -> None:
    """A lexical query lands on the section using that wording."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    results = retriever.search("M-factors summation method", k=3, mode="bm25")
    assert results
    assert results[0].chunk.section_id == "4.1.3.5"
    assert results[0].retriever == "bm25"


def test_bm25_matches_a_section_number(fake_index: PurpleBookIndex) -> None:
    """Dotted section numbers survive tokenisation, so they are searchable."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    results = retriever.search("3.1.3.6", k=3, mode="bm25")
    assert results
    assert results[0].chunk.section_id == "3.1.3.6"


def test_dense_uses_the_configured_ranking(fake_index: PurpleBookIndex) -> None:
    """Dense results follow the vector store's order."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    results = retriever.search("anything", k=3, mode="dense")
    assert [r.chunk.chunk_id for r in results] == ["3.2.3.3", "Table 3.2.3", "3.1.3.6"]
    assert [r.rank for r in results] == [1, 2, 3]


def test_chapter_filter_restricts_results(fake_index: PurpleBookIndex) -> None:
    """A chapter filter excludes everything outside it."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    results = retriever.search("mixtures", k=5, chapter="4.1")
    assert results
    assert {r.chunk.chapter for r in results} == {"4.1"}


def test_part_filter_restricts_results(fake_index: PurpleBookIndex) -> None:
    """The annexes can be searched on their own."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    results = retriever.search("precautionary statements", k=5, part="Annexes")
    assert results
    assert {r.chunk.part for r in results} == {"Annexes"}


def test_filter_with_no_matches_returns_nothing(fake_index: PurpleBookIndex) -> None:
    """An empty filter result is empty, not unfiltered."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    assert retriever.search("mixtures", k=5, chapter="9.9") == []


def test_empty_query_returns_nothing(fake_index: PurpleBookIndex) -> None:
    """A blank query is not a search."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    assert retriever.search("   ", k=5) == []
    assert retriever.search("mixtures", k=0) == []


def test_results_are_ranked_from_one(fake_index: PurpleBookIndex) -> None:
    """Ranks are contiguous and start at one."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    results = retriever.search("additivity formula mixtures", k=4)
    assert [r.rank for r in results] == list(range(1, len(results) + 1))
    assert all(r.retriever == "hybrid" for r in results)


def test_k_caps_the_result_count(fake_index: PurpleBookIndex) -> None:
    """At most k results come back."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    assert len(retriever.search("mixtures additivity", k=2)) <= 2


# --------------------------------------------------------------------------------------
# Reciprocal rank fusion
# --------------------------------------------------------------------------------------


def test_rrf_rewards_agreement() -> None:
    """An item both retrievers rank well beats one only a single retriever found."""
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "d"]])
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["d"]


def test_rrf_scores_match_the_formula() -> None:
    """Each list contributes 1/(k + rank)."""
    scores = reciprocal_rank_fusion([["a"], ["a"]], k=RRF_K)
    assert scores["a"] == pytest.approx(2 / (RRF_K + 1))


def test_rrf_handles_an_empty_list() -> None:
    """A retriever returning nothing does not break fusion."""
    scores = reciprocal_rank_fusion([[], ["a", "b"]])
    assert scores["a"] > scores["b"]


def test_hybrid_outranks_a_single_retriever_miss(fixture_chunks: list[Chunk]) -> None:
    """Fusion promotes the chunk both sides like over the dense favourite.

    The dense side is configured to rank an unrelated section first; BM25 ranks the aquatic
    section first because the query uses its words. Fusion must put the agreed chunk on top.
    """
    index = PurpleBookIndex(
        chunks=fixture_chunks,
        client=FakeQdrantClient(["3.3.2.1", "4.1.3.5", "3.2.3.3"]),
        collection_name="test",
    )
    retriever = Retriever(index=index, embed_query=fake_embedder)
    results = retriever.search("summation method M-factors Category 1", k=3)
    assert results[0].chunk.section_id == "4.1.3.5"


def test_tokenise_keeps_codes_and_numbers_whole() -> None:
    """H-codes and section numbers must not be split apart."""
    tokens = tokenise("See §3.2.3.3 and H314")
    assert "3.2.3.3" in tokens
    assert "h314" in tokens
    assert "3" not in tokens  # the section number must not be split on its dots


# --------------------------------------------------------------------------------------
# Tests needing the real index
# --------------------------------------------------------------------------------------

index_missing = not ((INDEX_DIR / "chunks.jsonl").exists() and (INDEX_DIR / "qdrant").exists())


@pytest.mark.requires_index
@pytest.mark.skipif(index_missing, reason="data/index not built")
def test_real_index_has_the_additivity_section() -> None:
    """The built index contains the skin additivity provision and can cite it."""
    from sds_agent.rag.index import load_index

    retriever = Retriever(index=load_index())
    section = retriever.get_section("3.2.3.3")
    assert section is not None
    assert "UN GHS Rev.11 §3.2.3.3" in section.citation


@pytest.mark.requires_index
@pytest.mark.skipif(index_missing, reason="data/index not built")
def test_real_index_retrieves_for_a_real_query() -> None:
    """A realistic query returns passages from the expected chapter."""
    from sds_agent.rag.index import load_index

    retriever = Retriever(index=load_index())
    results = retriever.search("additivity formula skin corrosion mixture", k=3)
    assert results
    assert any(result.chunk.chapter.startswith("3.2") for result in results)


@pytest.mark.requires_index
@pytest.mark.skipif(index_missing, reason="data/index not built")
def test_chunks_file_is_where_the_index_expects(tmp_path: Path) -> None:
    """The persisted chunk file loads."""
    from sds_agent.rag.index import read_chunks

    assert read_chunks()


def test_get_section_prefers_the_body_over_an_annex() -> None:
    """A bare section number means the body section, not an annex that reuses the number."""
    from sds_agent.rag.index import PurpleBookIndex
    from tests.unit.rag.conftest import chunk as make_chunk

    body = make_chunk("3.3.2", "Eye damage criteria.", chapter="3.3", page_start=147)
    annex = make_chunk(
        "3.3.2", "Biodegradation test conditions.", chapter="3.3", page_start=537
    ).model_copy(update={"chunk_id": "A9/3.3.2", "annex": 9, "part": "Annexes"})
    index = PurpleBookIndex(
        chunks=[annex, body], client=FakeQdrantClient([]), collection_name="test"
    )
    retriever = Retriever(index=index, embed_query=fake_embedder)

    assert retriever.get_section("3.3.2") is body
    assert retriever.get_section("3.3.2", annex=9) is annex
    assert retriever.get_section("3.3.2", annex=4) is None


def test_get_sections_returns_every_chunk_of_one_provision() -> None:
    """A table continued over a page break is one provision in several chunks.

    ``get_section`` answers "where does this section start?" and returns one of them.
    ``get_sections`` answers "which pages is it printed on?", which is what checking a
    citation needs, so it returns all of them in document order.
    """
    from sds_agent.rag.index import PurpleBookIndex
    from tests.unit.rag.conftest import chunk as make_chunk

    first = make_chunk("Table 3.4.8", "Criteria.", chapter="3.4", page_start=189, is_table=True)
    second = make_chunk(
        "Table 3.4.8", "Criteria (cont'd).", chapter="3.4", page_start=190, is_table=True
    ).model_copy(update={"chunk_id": "Table 3.4.8@p190"})
    third = make_chunk(
        "Table 3.4.8",
        "Criteria (cont'd).",
        chapter="3.4",
        page_start=191,
        page_end=195,
        is_table=True,
    ).model_copy(update={"chunk_id": "Table 3.4.8@p191"})
    index = PurpleBookIndex(
        chunks=[first, second, third], client=FakeQdrantClient([]), collection_name="test"
    )
    retriever = Retriever(index=index, embed_query=fake_embedder)

    assert [chunk.pages for chunk in retriever.get_sections("Table 3.4.8")] == [
        "189",
        "190",
        "191-195",
    ]
    assert retriever.get_sections("table  3.4.8") != [], "matched exactly, but not literally"
    assert retriever.get_sections("9.9.9") == []
    one = retriever.get_section("Table 3.4.8")
    assert one in (first, second, third), "the lookup still answers with a single chunk"


def test_get_sections_separates_the_body_from_an_annex() -> None:
    """The annexes renumber from scratch, so listing a section id respects the annex."""
    from sds_agent.rag.index import PurpleBookIndex
    from tests.unit.rag.conftest import chunk as make_chunk

    body = make_chunk("3.3.2", "Eye damage criteria.", chapter="3.3", page_start=147)
    annex = make_chunk(
        "3.3.2", "Biodegradation test conditions.", chapter="3.3", page_start=537
    ).model_copy(update={"chunk_id": "A9/3.3.2", "annex": 9, "part": "Annexes"})
    index = PurpleBookIndex(
        chunks=[annex, body], client=FakeQdrantClient([]), collection_name="test"
    )
    retriever = Retriever(index=index, embed_query=fake_embedder)

    assert retriever.get_sections("3.3.2") == [body]
    assert retriever.get_sections("3.3.2", annex=9) == [annex]
    assert retriever.get_sections("3.3.2", annex=4) == []


def test_get_section_prefers_the_chunk_that_sits_in_sequence() -> None:
    """A number repeated inside a decision-logic flowchart must not win the lookup.

    §3.1.3.6.2.3 appears twice in the real document: inside the Figure 3.1.1 flowchart on
    page 118, and as the provision itself on page 122. The provision is the one whose
    predecessor is its numeric sibling, §3.1.3.6.2.2; the flowchart copy follows §3.1.3.3.
    Length cannot tell them apart — the flowchart chunk is the longer of the two.
    """
    from sds_agent.rag.index import PurpleBookIndex
    from tests.unit.rag.conftest import chunk as make_chunk

    before_figure = make_chunk(
        "3.1.3.3", "In order to make use of all available data.", chapter="3.1"
    )
    flowchart = make_chunk(
        "3.1.3.6.2.3",
        "3.1.3.6.2.3 Test data on the mixture as a whole Yes No Sufficient data available "
        "on similar mixtures to estimate classification hazards Apply bridging principles.",
        chapter="3.1",
        page_start=118,
    ).model_copy(update={"chunk_id": "3.1.3.6.2.3#flowchart"})
    sibling = make_chunk("3.1.3.6.2.2", "Where an ATE is not available.", chapter="3.1")
    provision = make_chunk(
        "3.1.3.6.2.3",
        "3.1.3.6.2.3 If the total concentration of the relevant ingredients with unknown "
        "acute toxicity is 10 per cent or less, the formula should be used.",
        chapter="3.1",
        page_start=122,
    )
    index = PurpleBookIndex(
        chunks=[before_figure, flowchart, sibling, provision],
        client=FakeQdrantClient([]),
        collection_name="test",
    )
    retriever = Retriever(index=index, embed_query=fake_embedder)

    found = retriever.get_section("3.1.3.6.2.3")
    assert found is provision
    assert found.page_start == 122
    assert len(flowchart.text) > len(provision.text), "length must not be the discriminator"


# --------------------------------------------------------------------------------------
# Ranking adjustments measured in eval/reports/rag_retrieval.md
# --------------------------------------------------------------------------------------


def logic_index() -> PurpleBookIndex:
    """An index holding a decision-logic flowchart and the provision it points at.

    Both mention the same subject; only the provision states the rule. The flowchart is put
    first in the dense ranking, which is what it does on the real index.
    """
    chunks = [
        Chunk(
            chunk_id="3.2.5.2",
            chapter="3.2",
            section_id="3.2.5.2",
            section_title="Decision logic 3.2.2 for skin corrosion/irritation",
            page_start=138,
            page_end=138,
            text=(
                "Decision logic 3.2.2 for skin corrosion/irritation Classification of mixtures "
                "on the basis of information on ingredients additivity bridging principles"
            ),
        ),
        Chunk(
            chunk_id="3.2.3.3.2",
            chapter="3.2",
            section_id="3.2.3.3.2",
            section_title="",
            page_start=135,
            page_end=135,
            text=(
                "The approach to classification of mixtures as corrosive or irritant to skin is "
                "based on the theory of additivity, such that each ingredient contributes."
            ),
        ),
    ]
    return PurpleBookIndex(
        chunks=chunks,
        client=FakeQdrantClient(["3.2.5.2", "3.2.3.3.2"]),
        collection_name="test",
    )


def test_a_decision_logic_flowchart_is_discounted() -> None:
    """The provision overtakes the flowchart that merely points at it."""
    index = logic_index()
    unpenalised = Retriever(
        index=index, embed_query=fake_embedder, decision_logic_penalty=1.0
    ).search("additivity skin corrosion mixture", k=2)
    assert [result.chunk.section_id for result in unpenalised] == ["3.2.5.2", "3.2.3.3.2"]

    penalised = Retriever(index=index, embed_query=fake_embedder).search(
        "additivity skin corrosion mixture", k=2
    )
    assert [result.chunk.section_id for result in penalised] == ["3.2.3.3.2", "3.2.5.2"]


def test_the_discount_is_the_measured_default() -> None:
    """The default is the value the ablation kept, not an arbitrary one."""
    assert Retriever(index=logic_index(), embed_query=fake_embedder).decision_logic_penalty == (
        DECISION_LOGIC_PENALTY
    )
    assert 0.0 < DECISION_LOGIC_PENALTY < 1.0


def test_only_a_title_starting_with_decision_logic_is_discounted(
    fake_index: PurpleBookIndex,
) -> None:
    """A provision that merely mentions a decision logic keeps its full score."""
    retriever = Retriever(index=fake_index, embed_query=fake_embedder)
    assert retriever._weight("3.2.3.3") == 1.0
    assert retriever._weight("unknown-chunk") == 1.0


def test_reranking_follows_the_cross_encoder(fixture_chunks: list[Chunk]) -> None:
    """With reranking on, the cross-encoder's order decides the result order.

    The scorer is injected, so no model is loaded and nothing is downloaded.
    """
    index = PurpleBookIndex(
        chunks=fixture_chunks,
        client=FakeQdrantClient([chunk.chunk_id for chunk in fixture_chunks]),
        collection_name="test",
    )
    asked: list[tuple[str, int]] = []

    def scorer(query: str, texts: list[str]) -> list[float]:
        """Prefer the last candidate, so the effect is unmistakable."""
        asked.append((query, len(texts)))
        return [float(position) for position in range(len(texts))]

    plain = Retriever(index=index, embed_query=fake_embedder).search("mixture", k=3)
    reranked = Retriever(
        index=index, embed_query=fake_embedder, rerank=True, rerank_scores=scorer
    ).search("mixture", k=3)

    assert asked and asked[0][0] == "mixture"
    assert [result.chunk.chunk_id for result in reranked] != [
        result.chunk.chunk_id for result in plain
    ]
    assert [result.rank for result in reranked] == [1, 2, 3]
    assert [result.score for result in reranked] == sorted(
        (result.score for result in reranked), reverse=True
    )


def test_reranking_is_off_unless_asked_for(fixture_chunks: list[Chunk]) -> None:
    """The default must not reach for a cross-encoder."""

    def explode(query: str, texts: list[str]) -> list[float]:
        raise AssertionError("the cross-encoder must not be consulted by default")

    index = PurpleBookIndex(
        chunks=fixture_chunks,
        client=FakeQdrantClient([chunk.chunk_id for chunk in fixture_chunks]),
        collection_name="test",
    )
    retriever = Retriever(index=index, embed_query=fake_embedder, rerank_scores=explode)
    assert retriever.rerank is False
    assert retriever.search("mixture", k=3)


def test_reranking_only_reorders_the_candidate_window(fixture_chunks: list[Chunk]) -> None:
    """Candidates beyond the window keep their fused order behind the reranked ones."""
    index = PurpleBookIndex(
        chunks=fixture_chunks,
        client=FakeQdrantClient([chunk.chunk_id for chunk in fixture_chunks]),
        collection_name="test",
    )
    retriever = Retriever(
        index=index,
        embed_query=fake_embedder,
        rerank=True,
        rerank_candidates=2,
        rerank_scores=lambda query, texts: [1.0, 2.0][: len(texts)],
    )
    results = retriever.search("mixture classification", k=4)
    assert len(results) == 4
    assert [result.rank for result in results] == [1, 2, 3, 4]


def test_a_scorer_returning_the_wrong_count_is_ignored(fixture_chunks: list[Chunk]) -> None:
    """A cross-encoder that answers inconsistently must not drop or duplicate results."""
    index = PurpleBookIndex(
        chunks=fixture_chunks,
        client=FakeQdrantClient([chunk.chunk_id for chunk in fixture_chunks]),
        collection_name="test",
    )
    plain = Retriever(index=index, embed_query=fake_embedder).search("mixture", k=3)
    broken = Retriever(
        index=index,
        embed_query=fake_embedder,
        rerank=True,
        rerank_scores=lambda query, texts: [1.0],
    ).search("mixture", k=3)
    assert [result.chunk.chunk_id for result in broken] == [
        result.chunk.chunk_id for result in plain
    ]
