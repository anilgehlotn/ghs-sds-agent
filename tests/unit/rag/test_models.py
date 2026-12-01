"""Chunk metadata and citation formatting."""

import pytest
from pydantic import ValidationError

from sds_agent.rag.models import Chunk, RetrievedChunk, estimate_tokens
from tests.unit.rag.conftest import chunk as make_chunk


def test_citation_for_a_numbered_section() -> None:
    """A provision cites with the section sign and its page."""
    chunk = make_chunk("3.2.3.3", "text", page_start=152)
    assert chunk.citation == "UN GHS Rev.11 §3.2.3.3, p. 152"


def test_citation_spans_a_page_range() -> None:
    """A section crossing pages cites both."""
    chunk = make_chunk("3.1.3.6", "text", page_start=120, page_end=122)
    assert chunk.citation == "UN GHS Rev.11 §3.1.3.6, p. 120-122"


def test_citation_for_a_table_has_no_section_sign() -> None:
    """A table is named, not sectioned."""
    chunk = make_chunk("Table 3.2.3", "text", page_start=153, is_table=True)
    assert chunk.citation == "UN GHS Rev.11 Table 3.2.3, p. 153"


def test_citation_for_an_annex_section() -> None:
    """Annex sections cite the same way as body sections."""
    chunk = make_chunk("A3.1.1", "text", chapter="A3", page_start=320)
    assert chunk.citation == "UN GHS Rev.11 §A3.1.1, p. 320"


def test_citation_follows_the_revision() -> None:
    """A chunk from another revision cites that revision."""
    chunk = make_chunk("3.2.3.3", "text", page_start=152).model_copy(update={"revision": "Rev.10"})
    assert chunk.citation == "UN GHS Rev.10 §3.2.3.3, p. 152"


def test_retrieved_chunk_exposes_the_citation() -> None:
    """A retrieval result cites its chunk."""
    result = RetrievedChunk(chunk=make_chunk("3.2.3.3", "text", page_start=152), score=0.5, rank=1)
    assert result.citation == "UN GHS Rev.11 §3.2.3.3, p. 152"
    assert result.retriever == "hybrid"


def test_rank_must_be_positive() -> None:
    """Ranks start at one."""
    with pytest.raises(ValidationError):
        RetrievedChunk(chunk=make_chunk("3.2.1", "text"), score=0.5, rank=0)


def test_chunk_forbids_unknown_fields() -> None:
    """The metadata shape is fixed."""
    with pytest.raises(ValidationError):
        Chunk(
            chunk_id="x",
            chapter="3.2",
            section_id="3.2.1",
            page_start=1,
            page_end=1,
            text="t",
            unexpected="no",
        )


def test_chunk_round_trips_through_json() -> None:
    """Chunks persist to JSON lines and back."""
    chunk = make_chunk("3.2.3.3", "some text", page_start=152, page_end=153)
    assert Chunk.model_validate_json(chunk.model_dump_json()) == chunk


@pytest.mark.parametrize(
    ("text", "minimum"),
    [("one two three", 3), ("", 1), ("a" * 50, 1)],
)
def test_token_estimate_is_monotonic(text: str, minimum: int) -> None:
    """The estimate grows with the text and never returns zero."""
    assert estimate_tokens(text) >= minimum


def test_token_estimate_grows_with_length() -> None:
    """More words means more tokens."""
    assert estimate_tokens("one two three") < estimate_tokens("one two three four five six")
