"""Chunking the Purple Book's structure, on synthetic pages."""

import pytest

from sds_agent.rag.chunking import (
    ITALIC_FLAG,
    Page,
    TextLine,
    _styled_majority,
    chapter_of,
    chunk_text_pages,
    clean_pages,
    find_repeated_lines,
    is_toc_line,
    looks_like_table,
    part_of,
    split_sections,
)
from sds_agent.rag.models import estimate_tokens
from tests.unit.rag.conftest import RUNNING_FOOTER, RUNNING_HEADER


def by_section(chunks: list) -> dict[str, object]:
    """Chunks keyed by section id."""
    mapping: dict[str, object] = {}
    for chunk in chunks:
        mapping.setdefault(chunk.section_id, chunk)
    return mapping


def test_sections_are_found(synthetic_pages: list[Page]) -> None:
    """Every numbered section in the fixture becomes a chunk."""
    chunks = chunk_text_pages(synthetic_pages)
    found = set(by_section(chunks))
    assert {"3.2.1", "3.2.3", "3.2.3.3", "3.1.3.6", "A3.1.1", "Table 3.2.3"} <= found


def test_section_titles_are_captured(synthetic_pages: list[Page]) -> None:
    """The text after the number is the title."""
    sections = by_section(chunk_text_pages(synthetic_pages))
    assert sections["3.2.1"].section_title == "Definitions"
    assert (
        sections["3.2.3.3"].section_title
        == "Classification of mixtures when data are not available for the mixture"
    )
    assert sections["A3.1.1"].section_title == "Precautionary statements for flammable liquids"


def test_page_ranges_span_the_section(synthetic_pages: list[Page]) -> None:
    """A section continuing onto the next page records both pages."""
    sections = by_section(chunk_text_pages(synthetic_pages))
    assert sections["3.2.3.3"].page_start == 152
    assert sections["3.2.3.3"].page_end == 153
    assert sections["3.2.1"].page_start == 151
    assert sections["3.2.1"].page_end == 151


def test_running_headers_and_footers_are_removed(synthetic_pages: list[Page]) -> None:
    """No chunk keeps the repeated header, footer or page number."""
    chunks = chunk_text_pages(synthetic_pages)
    assert chunks
    for chunk in chunks:
        assert RUNNING_HEADER not in chunk.text
        assert RUNNING_FOOTER not in chunk.text
        assert "- 152 -" not in chunk.text


def test_repeated_line_detection(synthetic_pages: list[Page]) -> None:
    """The header and footer are the lines that repeat across pages."""
    repeated = find_repeated_lines(synthetic_pages)
    assert RUNNING_HEADER in repeated
    assert RUNNING_FOOTER in repeated
    assert "3.2.1 Definitions" not in repeated


def test_table_of_contents_is_dropped(synthetic_pages: list[Page]) -> None:
    """Contents lines with dot leaders never reach a chunk."""
    chunks = chunk_text_pages(synthetic_pages)
    for chunk in chunks:
        assert "...." not in chunk.text
    cleaned = clean_pages(synthetic_pages)
    assert not any(is_toc_line(line.text) for page in cleaned for line in page.lines)


@pytest.mark.parametrize(
    ("line", "is_toc"),
    [
        ("3.2 Skin corrosion ............ 151", True),
        ("3.2 Skin corrosion                151", True),
        ("The sum of the concentrations is compared with 5%.", False),
        ("3.2.3.3 Classification of mixtures", False),
    ],
)
def test_toc_line_detection(line: str, is_toc: bool) -> None:
    """Dot leaders or wide padding before a page number mark a contents line."""
    assert is_toc_line(line) is is_toc


def test_tables_are_flagged(synthetic_pages: list[Page]) -> None:
    """A Table heading produces a chunk marked as a table."""
    sections = by_section(chunk_text_pages(synthetic_pages))
    table = sections["Table 3.2.3"]
    assert table.is_table is True
    assert "Skin Category 1" in table.text
    assert sections["3.2.1"].is_table is False


def test_table_detection_by_layout() -> None:
    """Column-spaced lines read as a table even without a Table heading."""
    assert looks_like_table(
        [
            "Category 1            >= 5%",
            "Category 2            >= 10%",
            "Category 3            >= 20%",
        ]
    )
    assert not looks_like_table(
        ["The sum of the concentrations of ingredients is compared with the limit."]
    )


@pytest.mark.parametrize(
    ("section_id", "chapter", "part"),
    [
        ("3.2.3.3", "3.2", "Chapter 3"),
        ("3.1.3.6.1", "3.1", "Chapter 3"),
        ("2.6.4.2", "2.6", "Chapter 2"),
        ("4.1.3.5.5", "4.1", "Chapter 4"),
        ("A3.1.1", "A3", "Annexes"),
        ("A4.3.4", "A4", "Annexes"),
        ("Table 3.2.3", "3.2", "Chapter 3"),
        ("1.4.10.5.3.1", "1.4", "Chapter 1"),
    ],
)
def test_chapter_and_part_derivation(section_id: str, chapter: str, part: str) -> None:
    """A section id says which chapter and part it belongs to."""
    assert chapter_of(section_id) == chapter
    assert part_of(section_id) == part


def test_long_sections_split_with_overlap() -> None:
    """A long section becomes several chunks that share text at the seam."""
    body = [f"Sentence {index} of a long provision about mixtures." for index in range(200)]
    pages = [
        Page(
            number=1,
            lines=[
                TextLine(text="3.2.3.3 ", bold=True),
                TextLine(text="A very long section", bold=True, italic=True),
                *body,
            ],
        )
    ]
    chunks = chunk_text_pages(pages, max_tokens=200, overlap_tokens=50)
    assert len(chunks) > 1
    assert all(chunk.section_id == "3.2.3.3" for chunk in chunks)
    assert [chunk.chunk_id for chunk in chunks] == [
        f"3.2.3.3#{index + 1}" for index in range(len(chunks))
    ]
    for chunk in chunks:
        assert estimate_tokens(chunk.text) <= 260
    first_lines = set(chunks[0].text.split("\n"))
    second_lines = set(chunks[1].text.split("\n"))
    assert first_lines & second_lines, "consecutive chunks should overlap"


def test_short_sections_are_not_split() -> None:
    """A section within the budget stays one chunk with no suffix."""
    pages = [
        Page(
            number=1,
            lines=[
                TextLine(text="3.2.1 ", bold=True),
                TextLine(text="Definitions", bold=True, italic=True),
                "Skin corrosion is irreversible damage to the skin.",
            ],
        )
    ]
    chunks = chunk_text_pages(pages, max_tokens=800)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "3.2.1"


def test_tables_are_never_split() -> None:
    """A long table stays whole, so no row is broken across chunks."""
    rows = [f"Ingredient {index}        >= {index}%" for index in range(300)]
    pages = [
        Page(
            number=1,
            lines=[TextLine(text="Table 3.2.3:  A long table", bold=True), *rows],
        )
    ]
    chunks = chunk_text_pages(pages, max_tokens=100)
    assert len(chunks) == 1
    assert chunks[0].is_table is True


def test_stray_headings_are_dropped() -> None:
    """A heading with no body is not worth indexing."""
    pages = [
        Page(
            number=1,
            lines=[
                TextLine(text="3.2.9 ", bold=True),
                TextLine(text="Orphan heading", bold=True, italic=True),
            ],
        )
    ]
    assert chunk_text_pages(pages) == []


def test_sections_carry_the_revision() -> None:
    """The revision is recorded on every chunk, for citations."""
    pages = [
        Page(
            number=5,
            lines=[
                TextLine(text="3.2.1 ", bold=True),
                TextLine(text="Definitions", bold=True, italic=True),
                "Skin corrosion is irreversible damage to the skin.",
            ],
        )
    ]
    chunks = chunk_text_pages(pages, revision="Rev.11")
    assert chunks[0].revision == "Rev.11"


def test_split_sections_ignores_text_before_the_first_heading() -> None:
    """Front matter before any numbered section is discarded."""
    pages = [
        Page(number=1, lines=["Some preface text with no section number."]),
        Page(
            number=2,
            lines=[
                TextLine(text="3.2.1 ", bold=True),
                TextLine(text="Definitions", bold=True, italic=True),
                "Skin corrosion is irreversible damage to the skin.",
            ],
        ),
    ]
    sections = split_sections(clean_pages(pages))
    assert [section.section_id for section in sections] == ["3.2.1"]


# --------------------------------------------------------------------------------------
# Regressions from the real Purple Book. Each fixture below is the exact line layout and
# styling that the first version of the chunker got wrong.
# --------------------------------------------------------------------------------------


def styled(text: str, *, bold: bool = False, italic: bool = False) -> TextLine:
    """One extracted line with styling, as PyMuPDF reports it."""
    return TextLine(text=text, bold=bold, italic=italic)


def test_section_number_alone_on_its_line_starts_a_section() -> None:
    """The real layout puts the number on its own line and the title on the next.

    The first chunker required both on one line, so §3.2.3.3 was never found at all.
    """
    pages = [
        Page(
            number=1,
            lines=[
                styled("3.2.3.3 ", bold=True),
                styled(
                    "Classification of mixtures when data are available for all ingredients ",
                    bold=True,
                    italic=True,
                ),
                styled("the mixture ", bold=True, italic=True),
                styled("3.2.3.3.1 "),
                styled(
                    "In order to make use of all available data for purposes of classifying "
                    "the skin corrosion/irritation hazards of mixtures, the following "
                    "assumption has been made."
                ),
            ],
        )
    ]
    sections = by_section(chunk_text_pages(pages))
    assert "3.2.3.3" in sections
    assert sections["3.2.3.3"].section_title.startswith("Classification of mixtures when data")
    assert "the mixture" in sections["3.2.3.3"].section_title
    assert "3.2.3.3.1" in sections
    assert sections["3.2.3.3.1"].section_title == ""
    assert "In order to make use" in sections["3.2.3.3.1"].text


def test_a_sentence_referring_to_a_table_is_not_a_table_caption() -> None:
    """Regular-weight prose that names a table is body text.

    Matching the number alone turned hundreds of cross-references into "tables": 173 of 322
    chunks were wrongly flagged.
    """
    pages = [
        Page(
            number=1,
            lines=[
                styled("3.2.3.3.3 "),
                styled(
                    "Table 3.2.3 below provides the cut-off value/concentration limits to be "
                    "used to determine if the mixture is considered to be corrosive or "
                    "irritant to the skin. "
                ),
            ],
        )
    ]
    chunks = chunk_text_pages(pages)
    assert [chunk.section_id for chunk in chunks] == ["3.2.3.3.3"]
    assert all(chunk.is_table is False for chunk in chunks)
    assert "Table 3.2.3 below provides" in chunks[0].text


def test_a_bold_table_caption_is_a_table_chunk() -> None:
    """The real caption is bold and carries its title inline after a colon."""
    pages = [
        Page(
            number=1,
            lines=[
                styled(
                    "Table 3.2.3:  Concentration of ingredients of a mixture classified as "
                    "skin Category 1, 2 or 3 ",
                    bold=True,
                ),
                styled("Sum of ingredients classified as:        Concentration triggering: "),
                styled("Skin Category 1                          >= 5%"),
                styled("Skin Category 2                          >= 10%"),
            ],
        )
    ]
    chunks = chunk_text_pages(pages)
    assert [chunk.section_id for chunk in chunks] == ["Table 3.2.3"]
    assert chunks[0].is_table is True
    assert chunks[0].section_title.startswith("Concentration of ingredients")
    assert chunks[0].citation == "UN GHS Rev.11 Table 3.2.3, p. 1"


@pytest.mark.parametrize("stray", ["0.425", "20.0", "5.1", "6.0", "8.5", "0.5"])
def test_stray_numbers_in_text_are_not_sections(stray: str) -> None:
    """Numbers from tables are not section headings.

    These exact values produced sections — and parts such as "Chapter 850" — in the first
    version, because any dotted number on its own line was taken as a heading.
    """
    pages = [
        Page(
            number=1,
            lines=[
                styled("3.1.3.6 "),
                styled("Classification of mixtures based on ingredients", bold=True, italic=True),
                styled("The acute toxicity estimate is derived from the additivity formula."),
                styled(stray),
                styled("mg/kg bodyweight for the oral route of exposure."),
            ],
        )
    ]
    chunks = chunk_text_pages(pages)
    assert [chunk.section_id for chunk in chunks] == ["3.1.3.6"]
    assert stray in chunks[0].text


def test_a_shallow_id_is_a_heading_only_when_styled() -> None:
    """``3.5`` is a chapter heading when styled and a table value when not."""
    plain = [
        Page(
            number=1,
            lines=[
                styled("3.1.1 "),
                styled("Definitions of skin corrosion and irritation are given in this part."),
                styled("3.5"),
            ],
        )
    ]
    assert [c.section_id for c in chunk_text_pages(plain)] == ["3.1.1"]

    heading = [
        Page(
            number=1,
            lines=[
                styled("3.5 ", bold=True),
                styled("Germ cell mutagenicity", bold=True, italic=True),
                styled("This chapter covers germ cell mutagens and their classification."),
            ],
        )
    ]
    assert [c.section_id for c in chunk_text_pages(heading)] == ["3.5"]


def test_an_italic_phrase_inside_body_text_is_not_a_title() -> None:
    """A paragraph emphasising a word or two is still a paragraph.

    §A3.2.1.1's first sentence contains an italic phrase; using "any styled span" as the test
    made that whole sentence the section's title.
    """
    pages = [
        Page(
            number=303,
            lines=[
                styled("A3.2.1.1 "),
                styled(
                    "A precautionary statement is a phrase which describes recommended "
                    "measures that should be taken to minimize adverse effects.",
                    italic=False,
                ),
            ],
        )
    ]
    sections = by_section(chunk_text_pages(pages))
    assert sections["A3.2.1.1"].section_title == ""
    assert "precautionary statement is a phrase" in sections["A3.2.1.1"].text


def test_style_majority_ignores_a_short_emphasis() -> None:
    """Character weighting decides whether a line counts as styled."""
    spans_mostly_plain = [
        {"text": "A precautionary statement is a phrase which describes ", "flags": 4},
        {"text": "recommended", "flags": 6},
        {"text": " measures to take.", "flags": 4},
    ]
    spans_mostly_italic = [{"text": "Aerosols", "flags": 6}, {"text": " ", "flags": 4}]
    assert _styled_majority(spans_mostly_plain, ITALIC_FLAG) is False
    assert _styled_majority(spans_mostly_italic, ITALIC_FLAG) is True


def test_printed_page_number_is_used_for_citations() -> None:
    """The book's printed page is what a citation must name, not the PDF page index.

    In the Rev. 11 file, printed page 135 is the 141st page of the PDF.
    """
    pages = [
        Page(
            number=141,
            pdf_number=141,
            lines=[
                styled("- 135 - "),
                styled("3.2.3.3.4 "),
                styled(
                    "Particular care must be taken when classifying mixtures containing "
                    "certain types of substances such as acids and bases."
                ),
            ],
        )
    ]
    chunk = chunk_text_pages(pages)[0]
    assert chunk.page_start == 135
    assert chunk.pdf_page_start == 141
    assert chunk.citation == "UN GHS Rev.11 §3.2.3.3.4, p. 135"


def test_pages_without_a_printed_number_fall_back_to_the_index() -> None:
    """A page with no printed number still cites something."""
    pages = [
        Page(
            number=7,
            lines=[
                styled("1.1.1 "),
                styled("Purpose of the globally harmonized system of classification."),
            ],
        )
    ]
    chunk = chunk_text_pages(pages)[0]
    assert chunk.page_start == 7


def test_annex_sections_are_distinguished_from_body_sections() -> None:
    """Annex 9 numbers its own sections, colliding with Chapter 3.3 in the body.

    The real document has §3.3.2 twice: "Health hazards" criteria on page 147 and
    "basic test conditions favouring biodegradation" inside Annex 9 on page 537. Without the
    annex recorded, the two were one chunk id and the citation was ambiguous.
    """
    pages = [
        Page(
            number=147,
            lines=[
                styled("3.3.2 "),
                styled(
                    "Serious eye damage and eye irritation are classified by the criteria "
                    "set out in this chapter."
                ),
            ],
        ),
        Page(number=301, lines=[styled("ANNEX 9", bold=True)]),
        Page(
            number=537,
            lines=[
                styled("3.3.2 "),
                styled(
                    "The basic test conditions favouring an assessment of the inherent "
                    "biodegradation potential are described here."
                ),
            ],
        ),
    ]
    chunks = chunk_text_pages(pages)
    assert [chunk.chunk_id for chunk in chunks] == ["3.3.2", "A9/3.3.2"]
    body, annex = chunks
    assert body.annex is None
    assert body.part == "Chapter 3"
    assert body.citation == "UN GHS Rev.11 §3.3.2, p. 147"
    assert annex.annex == 9
    assert annex.part == "Annexes"
    assert annex.citation == "UN GHS Rev.11 Annex 9 §3.3.2, p. 537"


def test_annex_native_ids_are_not_prefixed_twice() -> None:
    """A section already numbered ``A3.2.1.1`` keeps its own id and citation."""
    pages = [
        Page(number=301, lines=[styled("ANNEX 3", bold=True)]),
        Page(
            number=303,
            lines=[
                styled("A3.2.1.1 "),
                styled(
                    "A precautionary statement is a phrase describing recommended measures "
                    "to minimize adverse effects."
                ),
            ],
        ),
    ]
    chunk = chunk_text_pages(pages)[0]
    assert chunk.chunk_id == "A3.2.1.1"
    assert chunk.annex == 3
    assert chunk.citation == "UN GHS Rev.11 §A3.2.1.1, p. 303"


def test_contents_entries_do_not_start_an_annex() -> None:
    """The contents list ``Annex 1`` in regular type; only bold capitals start an annex.

    Accepting the contents entries set the annex counter to 11 before the body even began, so
    every body section was cited as being inside Annex 11.
    """
    pages = [
        Page(
            number=6,
            lines=[
                styled("CONTENTS", bold=True),
                styled("Annex 1"),
                styled("Annex 11"),
            ],
        ),
        Page(
            number=135,
            lines=[
                styled("3.2.3.3 ", bold=True),
                styled("Classification of mixtures", bold=True, italic=True),
                styled("Where the mixture itself has not been tested, additivity applies."),
            ],
        ),
    ]
    chunk = chunk_text_pages(pages)[0]
    assert chunk.annex is None
    assert chunk.citation == "UN GHS Rev.11 §3.2.3.3, p. 135"


def test_a_repeated_annex_header_does_not_split_a_section() -> None:
    """``ANNEX 3`` recurs as a running header; only a change of annex is a boundary."""
    pages = [
        Page(number=301, lines=[styled("ANNEX 3", bold=True)]),
        Page(
            number=303,
            lines=[
                styled("A3.2.1.1 "),
                styled("A precautionary statement is a phrase describing measures."),
            ],
        ),
        Page(
            number=304,
            lines=[
                styled("ANNEX 3", bold=True),
                styled("It continues onto the next page of the same annex."),
            ],
        ),
    ]
    chunks = chunk_text_pages(pages)
    assert len(chunks) == 1
    assert chunks[0].section_id == "A3.2.1.1"
    assert chunks[0].page_end == 304
    assert "ANNEX 3" not in chunks[0].text
    assert "continues onto the next page" in chunks[0].text


def test_duplicate_section_ids_get_unique_chunk_ids() -> None:
    """Two chunks may share a section number, but never a chunk id.

    §3.1.3.6.2.3 appears both inside the Figure 3.1.1 flowchart and as the provision itself.
    Identical chunk ids made the id-to-chunk map lose one of them, so a retrieval hit on one
    could return the other's text.
    """
    pages = [
        Page(
            number=118,
            lines=[
                styled("3.1.3.6.2.3 "),
                styled("Test data on the mixture as a whole Yes No Apply bridging principles."),
            ],
        ),
        Page(
            number=122,
            lines=[
                styled("3.1.3.6.2.3 "),
                styled(
                    "If the total concentration of the relevant ingredients with unknown "
                    "acute toxicity is 10 per cent or less, the formula should be used."
                ),
            ],
        ),
    ]
    chunks = chunk_text_pages(pages)
    assert [chunk.section_id for chunk in chunks] == ["3.1.3.6.2.3", "3.1.3.6.2.3"]
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(set(ids)) == 2, f"chunk ids must be unique, got {ids}"
    assert ids[1].endswith("@p122")


# --------------------------------------------------------------------------------------
# Layouts taken from the real document, each one a parse that went wrong
# --------------------------------------------------------------------------------------


def test_a_contents_leader_whose_page_number_is_its_own_line_is_dropped() -> None:
    """Annex 9's contents page must not become sections.

    The page numbers are right-aligned, so PyMuPDF reports each one as a line of its own and
    the leader line ends in dots with nothing to anchor a number pattern on. The section
    numbers beside them are real heading lines, so every entry opened a section whose whole
    body was a row of dots — and ``A9.2`` then resolved to the contents page rather than to
    the provision. Lines copied from PDF page 489.
    """
    pages = [
        Page(
            number=483,
            pdf_number=489,
            lines=[
                TextLine(text="Annex 9 ", bold=True),
                TextLine(text="GUIDANCE ON HAZARDS TO THE AQUATIC ENVIRONMENT ", bold=True),
                TextLine(text="Contents ", bold=True),
                TextLine(text="Page ", bold=True),
                TextLine(text="A9.2 ", bold=True),
                TextLine(text="The harmonized classification scheme " + "." * 84 + " "),
                TextLine(text="488 "),
                TextLine(text="A9.2.2 "),
                TextLine(text="Classification categories and criteria " + "." * 76 + " "),
                TextLine(text="488 "),
            ],
        )
    ]
    chunks = chunk_text_pages(pages)
    assert chunks == [], "a contents page holds no provisions to index"


def test_a_precautionary_placeholder_ending_in_dots_is_kept() -> None:
    """``gas/....`` is a statement to be cited, not a contents leader.

    Annex 3 writes a blank for the supplier to fill as an ellipsis, which a full stop turns
    into four dots. Treating any run of four dots at the end of a line as a contents entry
    deleted three real precautionary statements. Lines copied from PDF pages 321 and 366.
    """
    pages = [
        Page(
            number=315,
            pdf_number=321,
            lines=[
                TextLine(text="A3.3.1.3 ", bold=True),
                TextLine(text="P231 ", bold=False),
                TextLine(text="Handle and store contents under inert gas/....  ", bold=True),
                TextLine(text="P370 + P378 In case of fire: Use ... to extinguish. "),
                TextLine(text="– if water increases risk.... "),
            ],
        )
    ]
    text = "\n".join(chunk.text for chunk in chunk_text_pages(pages))
    assert "inert gas/...." in text
    assert "if water increases risk...." in text


@pytest.mark.parametrize(
    ("line", "is_toc"),
    [
        ("The harmonized classification scheme " + "." * 84 + " ", True),
        ("Handle and store contents under inert gas/....  ", False),
        ("– if water increases risk.... ", False),
        ("otherwise deemed necessary.... ", False),
    ],
)
def test_a_leader_is_longer_than_a_placeholder_ellipsis(line: str, is_toc: bool) -> None:
    """Dot count is what separates a contents leader from a statement's blank."""
    assert is_toc_line(line) is is_toc


def test_each_piece_of_a_split_section_cites_its_own_pages() -> None:
    """A long section's chunks must not all claim the section's whole page range.

    Annex 3's precautionary matrix ran from printed page 333 to 405 as one section. Every one
    of its twenty-two chunks inherited that range, so each cited "p. 333-405" — a citation a
    reviewer cannot check.
    """
    pages = [
        Page(
            number=number,
            pdf_number=number + 6,
            lines=[
                *([TextLine(text="A3.3.1.3 ", bold=True)] if number == 333 else []),
                *[
                    f"P{number}{index} A precautionary statement for the label, page {number}."
                    for index in range(40)
                ],
            ],
        )
        for number in (333, 334, 335)
    ]
    chunks = chunk_text_pages(pages, max_tokens=150, overlap_tokens=20)
    assert len(chunks) > 3
    assert all(chunk.section_id == "A3.3.1.3" for chunk in chunks)
    for chunk in chunks:
        assert chunk.page_start >= 333
        assert chunk.page_end <= 335
        assert chunk.page_end - chunk.page_start <= 1, "a piece spans the pages it came from"
        assert chunk.pdf_page_start == chunk.page_start + 6
    assert {chunk.page_start for chunk in chunks} == {333, 334, 335}


def test_a_hazard_class_block_in_the_annex_3_matrix_starts_a_chunk() -> None:
    """The precautionary matrix is split per hazard class.

    Its blocks carry no section number and no table caption — only the class name in bold
    capitals above the chapter it belongs to — so nothing closed A3.3.1.3 and one chunk mixed
    explosives with flammable liquids. Lines copied from PDF pages 339, 340 and 355.
    """
    pages = [
        Page(
            number=333,
            pdf_number=339,
            lines=[
                TextLine(text="A3.3.1.3 ", bold=True),
                "In the majority of cases, the recommended precautionary statements are "
                "independent, e.g. the phrases for explosive hazard do not modify those "
                "related to certain health hazards.",
            ],
        ),
        Page(
            number=334,
            pdf_number=340,
            lines=[
                TextLine(text="EXPLOSIVES ", bold=True),
                TextLine(text="(CHAPTER 2.1) ", bold=True),
                "P203 Obtain, read and follow all safety instructions before use.",
                "P210 Keep away from heat, hot surfaces, sparks and open flames.",
            ],
        ),
        Page(
            number=349,
            pdf_number=355,
            lines=[
                TextLine(text="FLAMMABLE LIQUIDS ", bold=True),
                TextLine(text="(CHAPTER 2.6) ", bold=True),
                "P233 Keep container tightly closed.",
                "P243 Take action to prevent static discharges.",
            ],
        ),
    ]
    chunks = chunk_text_pages(pages)
    titles = [chunk.section_title for chunk in chunks]
    assert "EXPLOSIVES (CHAPTER 2.1)" in titles
    assert "FLAMMABLE LIQUIDS (CHAPTER 2.6)" in titles

    by_title = {chunk.section_title: chunk for chunk in chunks}
    explosives = by_title["EXPLOSIVES (CHAPTER 2.1)"]
    flammable = by_title["FLAMMABLE LIQUIDS (CHAPTER 2.6)"]
    assert "P210" in explosives.text
    assert "P243" not in explosives.text, "one block must not swallow the next"
    assert "P233" in flammable.text
    assert flammable.page_start == 349
    assert explosives.page_start == 334
    assert all(chunk.section_id == "A3.3.1.3" for chunk in chunks)
    assert "EXPLOSIVES" not in chunks[0].text, "the class name heads its own block"


def test_a_lower_case_chapter_reference_is_not_a_block_heading() -> None:
    """``(chapter 2.15)`` runs through Annex 3's prose and must not split a section.

    It appears in lower case over fifty times in Section 2 of the annex; only the matrix sets
    the marker in bold capitals. Lines copied from PDF page 303.
    """
    pages = [
        Page(
            number=297,
            pdf_number=303,
            lines=[
                TextLine(text="A3.2.1.1 ", bold=True),
                "A precautionary statement is a phrase which describes recommended measures.",
                "Self-heating substances and mixtures",
                "(chapter 2.11)",
                "and Organic peroxides",
                "(chapter 2.15)",
            ],
        )
    ]
    chunks = chunk_text_pages(pages)
    assert len(chunks) == 1
    assert chunks[0].section_id == "A3.2.1.1"
    assert "(chapter 2.15)" in chunks[0].text
