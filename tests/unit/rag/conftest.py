"""Fixtures for the RAG tests: synthetic pages and a tiny in-memory index.

Nothing here reads the Purple Book or the network. The pages below imitate its layout — a
running header, numbered sections, a table, page numbers — so the chunker can be tested
without the PDF.
"""

from dataclasses import dataclass
from typing import Any

import pytest

from sds_agent.rag.chunking import Page, TextLine
from sds_agent.rag.index import PurpleBookIndex
from sds_agent.rag.models import Chunk

RUNNING_HEADER = "UN GHS Rev.11 — Part 3 Health hazards"
RUNNING_FOOTER = "Copyright United Nations"


def styled(text: str, *, bold: bool = False, italic: bool = False) -> TextLine:
    """One extracted line with styling, the way PyMuPDF reports it."""
    return TextLine(text=text, bold=bold, italic=italic)


def page(number: int, *lines: TextLine | str) -> Page:
    """A page wrapped in the running header, footer and printed page number.

    The printed number is written as the book writes it, so the page's own number can differ
    from its position in the file.
    """
    return Page(
        number=number,
        pdf_number=number + 6,
        lines=[styled(RUNNING_HEADER), *lines, styled(RUNNING_FOOTER), styled(f"- {number} -")],
    )


@pytest.fixture
def synthetic_pages() -> list[Page]:
    """Pages imitating the Purple Book's real structure.

    Section numbers sit alone on their line; titles are bold-italic; a table caption is bold
    and carries its title inline; a sentence merely naming a table is plain body text.
    """
    return [
        page(
            150,
            styled("CONTENTS", bold=True),
            styled("3.2 Skin corrosion/irritation ................................ 151"),
            styled("3.2.3 Classification criteria for mixtures ................... 152"),
        ),
        page(
            151,
            styled("3.2.1 ", bold=True),
            styled("Definitions", bold=True, italic=True),
            styled("Skin corrosion is the production of irreversible damage to the skin."),
            styled("Skin irritation is the production of reversible damage to the skin."),
        ),
        page(
            152,
            styled("3.2.3 ", bold=True),
            styled("Classification criteria for mixtures", bold=True, italic=True),
            styled("The criteria below apply when test data are not available."),
            styled("3.2.3.3 ", bold=True),
            styled(
                "Classification of mixtures when data are not available for the mixture",
                bold=True,
                italic=True,
            ),
            styled("Where the mixture itself has not been tested, additivity applies."),
            styled("The sum of the concentrations of Category 1 ingredients is compared with 5%."),
        ),
        page(
            153,
            styled("Continuing the additivity approach, a Category 1 ingredient counts ten"),
            styled("times as heavily toward Category 2 as a Category 2 ingredient does."),
            styled(
                "Table 3.2.3:  Concentration of ingredients classified as skin Category 1",
                bold=True,
            ),
            styled("Sum of ingredients classified as:      Concentration triggering:"),
            styled("Skin Category 1                        >= 5%"),
            styled("Skin Category 2                        >= 10%"),
        ),
        page(
            154,
            styled("3.1.3.6 ", bold=True),
            styled("Classification of mixtures based on ingredients", bold=True, italic=True),
            styled("Where the acute toxicity estimate is known for all ingredients, the ATE"),
            styled("of the mixture is estimated by the additivity formula."),
        ),
        page(
            155,
            styled("A3.1.1 ", bold=True),
            styled("Precautionary statements for flammable liquids", bold=True, italic=True),
            styled("P210 Keep away from heat, hot surfaces, sparks and open flames."),
        ),
    ]


@dataclass
class FakeQdrantPoint:
    """One stand-in Qdrant hit."""

    payload: dict[str, Any]


@dataclass
class FakeQdrantResponse:
    """A stand-in query response."""

    points: list[FakeQdrantPoint]


class FakeQdrantClient:
    """Returns a fixed dense ranking, so the fusion can be tested without embeddings."""

    def __init__(self, ranking: list[str]) -> None:
        self.ranking = ranking
        self.queries: list[str] = []

    def query_points(
        self, collection_name: str, query: Any, limit: int, with_payload: bool
    ) -> FakeQdrantResponse:
        """The configured ranking, truncated to the limit."""
        self.queries.append(collection_name)
        return FakeQdrantResponse(
            points=[
                FakeQdrantPoint(payload={"chunk_id": chunk_id}) for chunk_id in self.ranking[:limit]
            ]
        )


def chunk(
    section_id: str,
    text: str,
    *,
    chapter: str = "3.2",
    title: str = "",
    page_start: int = 100,
    page_end: int | None = None,
    is_table: bool = False,
    part: str = "Chapter 3",
) -> Chunk:
    """One fixture chunk."""
    return Chunk(
        chunk_id=section_id,
        chapter=chapter,
        section_id=section_id,
        section_title=title,
        page_start=page_start,
        page_end=page_end if page_end is not None else page_start,
        text=text,
        is_table=is_table,
        part=part,
    )


FIXTURE_CHUNKS: list[Chunk] = [
    chunk(
        "3.2.3.3",
        "Where the mixture itself has not been tested the additivity approach applies to "
        "skin corrosion and irritation.",
        title="Classification of mixtures when data are not available",
        page_start=152,
    ),
    chunk(
        "Table 3.2.3",
        "Sum of ingredients classified as skin Category 1 at or above 5 per cent.",
        title="Concentration of ingredients",
        page_start=153,
        is_table=True,
    ),
    chunk(
        "3.1.3.6",
        "The acute toxicity estimate of a mixture is derived by the additivity formula.",
        chapter="3.1",
        title="Classification of mixtures based on ingredients",
        page_start=120,
    ),
    chunk(
        "3.3.2.1",
        "Serious eye damage means tissue damage in the eye which is not fully reversible.",
        chapter="3.3",
        title="Definitions",
        page_start=170,
    ),
    chunk(
        "4.1.3.5",
        "The summation method applies M-factors to ingredients classified in Category 1.",
        chapter="4.1",
        title="Classification of mixtures",
        page_start=240,
        part="Chapter 4",
    ),
    chunk(
        "A3.1.1",
        "Precautionary statements for flammable liquids include P210 and P233.",
        chapter="A3",
        title="Precautionary statements",
        page_start=320,
        part="Annexes",
    ),
    chunk(
        "A4.3.4",
        "Section 4 of the safety data sheet covers first aid measures.",
        chapter="A4",
        title="First aid measures",
        page_start=400,
        part="Annexes",
    ),
]


@pytest.fixture
def fixture_chunks() -> list[Chunk]:
    """A handful of chunks standing in for the index."""
    return list(FIXTURE_CHUNKS)


def fake_embedder(query: str) -> list[float]:
    """A stand-in embedder: the fake vector store ignores the vector anyway.

    Its purpose is to keep the tests from loading a real embedding model, which would need the
    network on first use.
    """
    return [0.0] * 384


@pytest.fixture
def fake_index(fixture_chunks: list[Chunk]) -> PurpleBookIndex:
    """An index whose dense side returns a fixed ranking."""
    return PurpleBookIndex(
        chunks=fixture_chunks,
        client=FakeQdrantClient([c.chunk_id for c in fixture_chunks]),
        collection_name="test",
    )
