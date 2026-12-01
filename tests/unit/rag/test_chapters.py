"""The hazard class to Purple Book chapter mapping agents will retrieve with."""

import pytest

from sds_agent.models.hazard import HazardClass
from sds_agent.rag.chapters import HAZARD_CLASS_CHAPTERS, chapter_for_hazard_class
from sds_agent.rag.index import INDEX_DIR

index_missing = not ((INDEX_DIR / "chunks.jsonl").exists() and (INDEX_DIR / "qdrant").exists())


@pytest.mark.parametrize(
    ("hazard_class", "chapter"),
    [
        (HazardClass.SKIN_CORROSION_IRRITATION, "3.2"),
        (HazardClass.AQUATIC_ACUTE, "4.1"),
        (HazardClass.AQUATIC_CHRONIC, "4.1"),
        (HazardClass.FLAMMABLE_LIQUID, "2.6"),
        (HazardClass.CARCINOGENICITY, "3.6"),
        (HazardClass.ASPIRATION_HAZARD, "3.10"),
        (HazardClass.STOT_SINGLE_EXPOSURE, "3.8"),
        (HazardClass.STOT_REPEATED_EXPOSURE, "3.9"),
        (HazardClass.OXIDISING_LIQUID, "2.13"),
        (HazardClass.CORROSIVE_TO_METALS, "2.16"),
    ],
)
def test_a_hazard_class_maps_to_its_chapter(hazard_class: HazardClass, chapter: str) -> None:
    """Each hazard class resolves to the chapter that sets its criteria."""
    assert chapter_for_hazard_class(hazard_class) == chapter


@pytest.mark.parametrize(
    "hazard_class",
    [
        HazardClass.ACUTE_TOXICITY_ORAL,
        HazardClass.ACUTE_TOXICITY_DERMAL,
        HazardClass.ACUTE_TOXICITY_INHALATION,
    ],
)
def test_every_acute_toxicity_route_shares_chapter_3_1(hazard_class: HazardClass) -> None:
    """The routes are separate hazard classes but one chapter of criteria."""
    assert chapter_for_hazard_class(hazard_class) == "3.1"


def test_both_sensitisation_classes_share_chapter_3_4() -> None:
    """Respiratory and skin sensitisation are one chapter."""
    assert chapter_for_hazard_class(HazardClass.RESPIRATORY_SENSITISATION) == "3.4"
    assert chapter_for_hazard_class(HazardClass.SKIN_SENSITISATION) == "3.4"


def test_the_mapping_is_exhaustive() -> None:
    """Every hazard class the system classifies has a chapter.

    A class added without one would otherwise fail only when an agent retrieved for it.
    """
    missing = [member for member in HazardClass if member not in HAZARD_CLASS_CHAPTERS]
    assert missing == []


def test_chapters_look_like_chapter_numbers() -> None:
    """Each value is a Part 2, 3 or 4 chapter, as the chunker labels chapters."""
    for chapter in HAZARD_CLASS_CHAPTERS.values():
        part, _, section = chapter.partition(".")
        assert part in {"2", "3", "4"}
        assert section.isdigit()


def test_an_unmapped_class_fails_loudly() -> None:
    """The error says what to do, rather than surfacing a bare KeyError."""

    class Invented(str):
        """Stands in for a hazard class added without a chapter."""

    with pytest.raises(KeyError, match="add it to HAZARD_CLASS_CHAPTERS"):
        chapter_for_hazard_class(Invented("newly_invented_class"))  # type: ignore[arg-type]


@pytest.mark.requires_index
@pytest.mark.skipif(index_missing, reason="data/index not built")
def test_every_mapped_chapter_exists_in_the_parsed_document() -> None:
    """A chapter that the index does not hold would filter every result away.

    This is what keeps the mapping honest: the chapter labels come from the parsed book, so a
    number remembered rather than read would fail here.
    """
    from sds_agent.rag.index import read_chunks

    chapters = {chunk.chapter for chunk in read_chunks()}
    unknown = sorted(set(HAZARD_CLASS_CHAPTERS.values()) - chapters)
    assert unknown == []


@pytest.mark.requires_index
@pytest.mark.skipif(index_missing, reason="data/index not built")
def test_scoping_a_search_keeps_it_inside_the_chapter() -> None:
    """Retrieval scoped by a hazard class returns only that chapter's passages."""
    from sds_agent.rag.index import load_index
    from sds_agent.rag.retriever import Retriever

    retriever = Retriever(index=load_index())
    chapter = chapter_for_hazard_class(HazardClass.SKIN_CORROSION_IRRITATION)
    results = retriever.search("additivity formula for mixtures", k=5, chapter=chapter)
    assert results
    assert {result.chunk.chapter for result in results} == {chapter}
