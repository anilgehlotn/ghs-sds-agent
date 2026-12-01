"""Turn the Purple Book PDF into section-sized chunks.

The book is numbered throughout, so chunking follows its own structure rather than a sliding
window: one chunk per numbered section, split only when a section is long enough to hurt
retrieval.

Three details of the real document drive the implementation:

* **A section number sits on its own line**, with the title or the body text on the lines after
  it. A heading is therefore a line whose entire content is an identifier — which also stops a
  sentence such as "Table 3.2.3 below provides …" being mistaken for a table heading.
* **Titles are styled.** A titled section's number is bold and its title bold-italic; a plain
  numbered paragraph is regular text with no title. The font flags tell them apart, so titles
  are read rather than guessed.
* **The printed page number is not the PDF page index** — printed page 135 is the 141st page of
  the file. Citations use the printed number, because that is what a reader looks for.
"""

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sds_agent.rag.models import Chunk, estimate_tokens

MAX_CHUNK_TOKENS = 800
OVERLAP_TOKENS = 100
MIN_SECTION_TOKENS = 8
"""Shorter than this and a "section" is almost certainly a stray heading or page number."""

MAX_TITLE_LINES = 3
"""A title may wrap, but not indefinitely."""

ITALIC_FLAG = 2
BOLD_FLAG = 16

SECTION_ID_ONLY_RE = re.compile(
    r"""^
    (?P<section_id>
        (?:A\d{1,2}(?:\.\d{1,3})+)      # annex sections, e.g. A3.2.1.1
      | (?:[1-4](?:\.\d{1,3}){1,5})      # body sections, e.g. 3.2.3.3
    )
    \.?$
    """,
    re.VERBOSE,
)
"""A heading line holds nothing but the section number.

The body of the book is Parts 1 to 4, so a leading component outside that range is a number
from the text — a table cell such as ``20.0`` or ``0.425`` — and not a section.
"""

SHALLOW_ID_COMPONENTS = 2
"""An id this short (``3.5``) is only a heading when it is styled as one.

Numbers of that shape appear in tables constantly, so an unstyled one is data, not a section.
"""

TABLE_CAPTION_RE = re.compile(
    r"^(?P<section_id>(?:Table|Figure)\s+A?\d{1,2}(?:\.\d{1,3})*[a-z]?)\s*[:.]?\s*"
    r"(?P<title>.*)$"
)
"""A table or figure caption.

The caption is set in bold — ``Table 3.2.3:  Concentration of ingredients …`` — while a
sentence that merely refers to the table — ``Table 3.2.3 below provides …`` — is regular text.
Requiring bold is what tells them apart; matching the number alone treated hundreds of
cross-references as tables.
"""

ANNEX_HEADING_RE = re.compile(r"^ANNEX\s+(?P<number>\d{1,2})$")
"""The annexes renumber from scratch, so the current annex must be tracked.

Matched case-sensitively and only on a bold line: a real annex heading is set in bold
capitals (``ANNEX 1``), while the table of contents lists ``Annex 1`` in regular title
case. Accepting the contents entries put every body section inside "Annex 11".
"""

MIN_CAPS_HEADING_LETTERS = 3
"""Fewer letters than this and an all-capitals line is an abbreviation, not a heading."""

MATRIX_CHAPTER_RE = re.compile(
    r"^\(CHAPTERS?\s+\d{1,2}\.\d{1,2}(?:\s*(?:,|and|/)\s*\d{1,2}\.\d{1,2})*\)$"
)
"""The chapter reference under a hazard-class heading in the Annex 3 precautionary matrix.

Annex 3 Section 3 lays out seventy pages of precautionary statements as one block per hazard
class, headed by the class name in bold capitals and the chapter it belongs to — ``FLAMMABLE
LIQUIDS`` then ``(CHAPTER 2.6)``. Not one of those blocks carries a section number or a table
caption, so nothing closed section A3.3.1.3 and the whole matrix accreted onto it: a single
"section" spanning printed pages 333 to 405, cited as such and mixing every hazard class
together. The marker is matched only in bold and only with ``CHAPTER`` capitalised, which is
what separates a block heading from the running prose of Annex 3 Section 2, where
``(chapter 2.15)`` appears in lower case over fifty times.
"""


TOC_LINE_RE = re.compile(r"\.{4,}\s*\d+\s*$|\s{3,}\d+\s*$|\.{8,}\s*$")
"""A table-of-contents entry: a dot leader or wide padding running to a page number.

The third alternative catches a leader whose page number PyMuPDF reports as a line of its
own, which is how every contents page in the file is laid out — the number is right-aligned,
so ``A9.2 The harmonized classification scheme .....`` and ``488`` arrive separately and the
first two patterns never see a number to anchor on. Eight dots is the threshold because
precautionary statements really do end in a placeholder ellipsis followed by a full stop
(``Handle and store contents under inert gas/....``), and that text must survive; a real
leader runs for thirty dots or more.
"""
PAGE_NUMBER_RE = re.compile(r"^\s*-?\s*\d{1,4}\s*-?\s*$")
PRINTED_PAGE_RE = re.compile(r"^\s*-\s*(?P<number>\d{1,4})\s*-\s*$")
TABLE_ROW_HINT_RE = re.compile(r"\s{3,}\S")
"""Three or more spaces inside a line suggest tabular columns."""


@dataclass
class TextLine:
    """One extracted line, with the styling needed to spot a title."""

    text: str
    bold: bool = False
    italic: bool = False

    @property
    def stripped(self) -> str:
        """The line's text without surrounding space."""
        return self.text.strip()

    @property
    def is_styled(self) -> bool:
        """True when the line is set in bold or italic, as headings are."""
        return self.bold or self.italic


@dataclass
class Page:
    """One page's lines, numbered as the book prints it."""

    number: int
    lines: list[TextLine] = field(default_factory=list)
    pdf_number: int | None = None

    def __post_init__(self) -> None:
        """Accept plain strings as unstyled lines."""
        self.lines = [
            line if isinstance(line, TextLine) else TextLine(text=str(line)) for line in self.lines
        ]
        if self.pdf_number is None:
            self.pdf_number = self.number


@dataclass
class Section:
    """A numbered section being accumulated across pages."""

    section_id: str
    section_title: str = ""
    page_start: int = 0
    page_end: int = 0
    pdf_page_start: int = 0
    pdf_page_end: int = 0
    lines: list[str] = field(default_factory=list)
    line_pages: list[tuple[int, int]] = field(default_factory=list)
    """The printed and PDF page each body line came from, parallel to ``lines``.

    A section long enough to be split into several chunks must give each chunk the pages its
    own lines came from. Without this the pieces all inherited the whole section's range, so
    every one of the twenty-two pieces of the Annex 3 matrix cited "p. 333-405".
    """

    is_table: bool = False
    annex: int | None = None

    @property
    def heading(self) -> str:
        """The section's heading line: its number and, where it has one, its title."""
        return f"{self.section_id} {self.section_title}".strip()

    @property
    def text(self) -> str:
        """The section's text, with the heading first."""
        body = "\n".join(line for line in self.lines if line.strip())
        return f"{self.heading}\n{body}".strip() if body else self.heading

    def add_line(self, text: str, printed: int, pdf: int) -> None:
        """Append one body line together with the page it came from."""
        self.lines.append(text)
        self.line_pages.append((printed, pdf))

    def paged_lines(self) -> list[tuple[str, int, int]]:
        """Body lines with their pages, falling back to the section's own range.

        The fallback keeps a section built without page information — as the chunker's own
        unit tests do — splitting exactly as it did before.
        """
        if len(self.line_pages) == len(self.lines):
            return [
                (line, printed, pdf)
                for line, (printed, pdf) in zip(self.lines, self.line_pages, strict=True)
            ]
        return [(line, self.page_start, self.pdf_page_start) for line in self.lines]


def chapter_of(section_id: str) -> str:
    """The chapter a section belongs to.

    ``3.2.3.3`` belongs to ``3.2``; ``A3.2.1`` to ``A3``; ``Table 3.2.3`` to ``3.2``.
    """
    identifier = re.sub(r"^(?:Table|Figure)\s+", "", section_id).strip()
    if identifier.upper().startswith("A"):
        return identifier.split(".")[0].upper()
    parts = identifier.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else parts[0]


def part_of(section_id: str) -> str:
    """Which part of the book a section sits in, for reporting."""
    identifier = re.sub(r"^(?:Table|Figure)\s+", "", section_id).strip()
    if identifier.upper().startswith("A"):
        return "Annexes"
    head = identifier.split(".")[0]
    return f"Chapter {head}" if head.isdigit() else "Other"


def find_repeated_lines(pages: Sequence[Page], min_pages: int = 5) -> set[str]:
    """Lines that repeat across many pages: running headers and footers.

    Only the first and last two lines of each page are considered, so a phrase that happens to
    recur in body text is not removed.
    """
    counts: dict[str, int] = {}
    for page in pages:
        edges = page.lines[:2] + page.lines[-2:]
        for text in {line.stripped for line in edges if line.stripped}:
            counts[text] = counts.get(text, 0) + 1
    threshold = max(min_pages, len(pages) // 10)
    return {text for text, count in counts.items() if count >= threshold}


def is_toc_line(line: str) -> bool:
    """True for a table-of-contents entry."""
    return bool(TOC_LINE_RE.search(line))


def printed_page_number(page: Page) -> int | None:
    """The page number the book prints, read from its header or footer."""
    for line in page.lines[:2] + page.lines[-2:]:
        match = PRINTED_PAGE_RE.match(line.text)
        if match is not None:
            return int(match.group("number"))
    return None


def clean_pages(pages: Sequence[Page]) -> list[Page]:
    """Drop running headers and footers, page numbers and table-of-contents lines.

    The printed page number is taken from the header before it is removed, so citations can
    use it.
    """
    repeated = find_repeated_lines(pages)
    cleaned: list[Page] = []
    for page in pages:
        printed = printed_page_number(page)
        kept = [
            line
            for line in page.lines
            if line.stripped
            and line.stripped not in repeated
            and not PAGE_NUMBER_RE.match(line.text)
            and not is_toc_line(line.text)
        ]
        cleaned.append(
            Page(
                number=printed if printed is not None else page.number,
                lines=kept,
                pdf_number=page.pdf_number,
            )
        )
    return cleaned


def looks_like_table(lines: Iterable[str]) -> bool:
    """True when enough lines look like table rows."""
    rows = [line for line in lines if line.strip()]
    if not rows:
        return False
    hits = sum(1 for line in rows if TABLE_ROW_HINT_RE.search(line))
    return hits >= max(2, len(rows) // 3)


def match_heading(line: TextLine) -> tuple[str, bool, str] | None:
    """What a heading line declares: its id, whether it is a table, and any inline title.

    Returns None for a line that is not a heading.
    """
    text = line.stripped
    table = TABLE_CAPTION_RE.match(text)
    if table is not None:
        section_id = " ".join(table.group("section_id").split())
        title = table.group("title").strip()
        if line.bold or not title:
            return section_id, True, title
        return None

    section = SECTION_ID_ONLY_RE.match(text)
    if section is not None:
        section_id = section.group("section_id")
        if len(section_id.split(".")) <= SHALLOW_ID_COMPONENTS and not line.is_styled:
            return None
        return section_id, False, ""
    return None


def _is_caps_heading(text: str) -> bool:
    """True for a line set entirely in capitals, as a hazard-class heading is."""
    letters = [character for character in text if character.isalpha()]
    return len(letters) >= MIN_CAPS_HEADING_LETTERS and all(
        character.isupper() for character in letters
    )


def split_sections(pages: Sequence[Page]) -> list[Section]:
    """Group the cleaned pages into numbered sections.

    A heading line carries only the identifier. The styled lines that follow it are its title;
    everything else is body text.
    """
    sections: list[Section] = []
    current: Section | None = None
    expecting_title = False
    annex: int | None = None
    last_caps: str | None = None
    block: str | None = None

    for page in pages:
        for line in page.lines:
            if MATRIX_CHAPTER_RE.match(line.stripped) and line.bold:
                label = f"{last_caps} {line.stripped}".strip() if last_caps else line.stripped
                if label != block:
                    block = label
                    if current is not None:
                        # The class name was read as body text a line ago; it heads the block
                        # that starts here, so hand it over rather than leave it behind.
                        if last_caps is not None and current.lines[-1:] == [last_caps]:
                            current.lines.pop()
                            if current.line_pages:
                                current.line_pages.pop()
                        sections.append(current)
                        current = Section(
                            section_id=current.section_id,
                            section_title=label,
                            page_start=page.number,
                            page_end=page.number,
                            pdf_page_start=page.pdf_number or page.number,
                            pdf_page_end=page.pdf_number or page.number,
                            annex=annex,
                        )
                        expecting_title = False
                # The pair recurs as a running header on every page of the block, which is
                # neither a boundary nor body text.
                continue
            if line.bold and _is_caps_heading(line.stripped):
                last_caps = line.stripped

            annex_heading = ANNEX_HEADING_RE.match(line.stripped)
            if annex_heading is not None and line.bold:
                number = int(annex_heading.group("number"))
                if number != annex:
                    # A new annex begins, so whatever section was open ends here rather than
                    # swallowing the annex title page and everything after it.
                    if current is not None:
                        sections.append(current)
                        current = None
                    annex = number
                # The same heading recurs as a running header on later pages of the annex;
                # that is not a boundary, and it is not body text either.
                continue
            heading = match_heading(line)
            if heading is not None:
                if current is not None:
                    sections.append(current)
                section_id, is_table, inline_title = heading
                current = Section(
                    section_id=section_id,
                    section_title=inline_title,
                    page_start=page.number,
                    page_end=page.number,
                    pdf_page_start=page.pdf_number or page.number,
                    pdf_page_end=page.pdf_number or page.number,
                    is_table=is_table,
                    annex=annex,
                )
                expecting_title = not inline_title
                continue
            if current is None:
                continue

            title_lines = len(current.section_title.split("\n")) if current.section_title else 0
            if (
                expecting_title
                and (line.is_styled or current.is_table)
                and title_lines < MAX_TITLE_LINES
            ):
                current.section_title = (
                    f"{current.section_title} {line.stripped}".strip()
                    if current.section_title
                    else line.stripped
                )
            else:
                expecting_title = False
                current.add_line(line.stripped, page.number, page.pdf_number or page.number)
            current.page_end = page.number
            current.pdf_page_end = page.pdf_number or page.number

    if current is not None:
        sections.append(current)
    return sections


@dataclass
class Piece:
    """One chunk's worth of a section, with the pages its own lines came from."""

    text: str
    page_start: int
    page_end: int
    pdf_page_start: int
    pdf_page_end: int


def _split_long_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split text into overlapping windows, breaking on line boundaries.

    A line is never broken, so a table row stays intact wherever rows are one line each.
    """
    return [piece.text for piece in _window(_as_entries(text), max_tokens, overlap_tokens)]


def _as_entries(text: str) -> list[tuple[str, int, int]]:
    """Treat bare text as lines with no page information."""
    return [(line, 0, 0) for line in text.split("\n")]


def _window(
    entries: Sequence[tuple[str, int, int]], max_tokens: int, overlap_tokens: int
) -> list[Piece]:
    """Group paged lines into overlapping windows within the token budget.

    A line is never broken, so a table row stays intact wherever rows are one line each.
    Each window reports the pages of the lines it actually holds.
    """
    if not entries:
        return []
    whole = "\n".join(line for line, _, _ in entries)
    if estimate_tokens(whole) <= max_tokens:
        return [_to_piece(entries)]

    windows: list[list[tuple[str, int, int]]] = []
    current: list[tuple[str, int, int]] = []
    for entry in entries:
        candidate = [*current, entry]
        if current and estimate_tokens("\n".join(line for line, _, _ in candidate)) > max_tokens:
            windows.append(current)
            overlap: list[tuple[str, int, int]] = []
            for previous in reversed(current):
                joined = "\n".join(line for line, _, _ in [previous, *overlap])
                if estimate_tokens(joined) > overlap_tokens:
                    break
                overlap.insert(0, previous)
            current = [*overlap, entry]
        else:
            current = candidate
    if current:
        windows.append(current)
    return [_to_piece(window) for window in windows]


def _to_piece(entries: Sequence[tuple[str, int, int]]) -> Piece:
    """One window's text and the span of pages its lines came from."""
    printed = [page for _, page, _ in entries if page]
    pdf = [page for _, _, page in entries if page]
    return Piece(
        text="\n".join(line for line, _, _ in entries),
        page_start=min(printed) if printed else 0,
        page_end=max(printed) if printed else 0,
        pdf_page_start=min(pdf) if pdf else 0,
        pdf_page_end=max(pdf) if pdf else 0,
    )


def section_pieces(section: Section, max_tokens: int, overlap_tokens: int) -> list[Piece]:
    """Split one section into the pieces that become chunks.

    The heading leads the first piece. A table is never split, so no row is broken.
    """
    heading = section.heading
    body = [(line, printed, pdf) for line, printed, pdf in section.paged_lines() if line.strip()]
    whole = Piece(
        text=section.text,
        page_start=section.page_start,
        page_end=section.page_end,
        pdf_page_start=section.pdf_page_start,
        pdf_page_end=section.pdf_page_end,
    )
    if not body:
        return [whole]

    pieces = _window(body, max_tokens, overlap_tokens)
    if len(pieces) <= 1:
        return [whole]
    first = pieces[0]
    pieces[0] = Piece(
        text=f"{heading}\n{first.text}".strip() if heading else first.text,
        page_start=first.page_start or section.page_start,
        page_end=first.page_end or section.page_end,
        pdf_page_start=first.pdf_page_start or section.pdf_page_start,
        pdf_page_end=first.pdf_page_end or section.pdf_page_end,
    )
    return [
        Piece(
            text=piece.text,
            page_start=piece.page_start or section.page_start,
            page_end=piece.page_end or section.page_end,
            pdf_page_start=piece.pdf_page_start or section.pdf_page_start,
            pdf_page_end=piece.pdf_page_end or section.pdf_page_end,
        )
        for piece in pieces
    ]


def sections_to_chunks(
    sections: Sequence[Section],
    *,
    revision: str = "Rev.11",
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    """Turn sections into chunks, splitting the long ones."""
    chunks: list[Chunk] = []
    used_ids: set[str] = set()
    for section in sections:
        if estimate_tokens(section.text) < MIN_SECTION_TOKENS:
            continue
        is_table = section.is_table or looks_like_table(section.lines)
        pieces = (
            [
                Piece(
                    text=section.text,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    pdf_page_start=section.pdf_page_start,
                    pdf_page_end=section.pdf_page_end,
                )
            ]
            if is_table
            else section_pieces(section, max_tokens, overlap_tokens)
        )
        bare_id = re.sub(r"^(?:Table|Figure)\s+", "", section.section_id)
        prefix = (
            f"A{section.annex}/"
            if section.annex is not None and not bare_id.upper().startswith("A")
            else ""
        )
        for index, piece in enumerate(pieces):
            suffix = f"#{index + 1}" if len(pieces) > 1 else ""
            chunk_id = f"{prefix}{section.section_id}{suffix}"
            if chunk_id in used_ids:
                # A number also appears alone inside decision-logic flowcharts, so the same
                # section id can be produced twice. Ids must stay unique: they key the vector
                # store's payloads, and a collision would hand back another passage's text.
                chunk_id = f"{chunk_id}@p{piece.page_start or section.page_start}"
            used_ids.add(chunk_id)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    revision=revision,
                    chapter=chapter_of(section.section_id),
                    section_id=section.section_id,
                    section_title=section.section_title,
                    page_start=piece.page_start,
                    page_end=piece.page_end,
                    pdf_page_start=piece.pdf_page_start or None,
                    pdf_page_end=piece.pdf_page_end or None,
                    text=piece.text,
                    is_table=is_table,
                    part=("Annexes" if section.annex is not None else part_of(section.section_id)),
                    annex=section.annex,
                )
            )
    return chunks


def _styled_majority(spans: Sequence[dict], flag: int) -> bool:
    """True when most of a line's characters carry one font flag.

    Body text often emphasises a word or two, so a line that merely *contains* an italic span
    is not a heading. Weighting by characters keeps a wholly italic sub-heading recognised
    while ignoring an italic phrase inside a paragraph.
    """
    total = 0
    styled = 0
    for span in spans:
        weight = len(str(span.get("text", "")).strip())
        if not weight:
            continue
        total += weight
        if int(span.get("flags", 0)) & flag:
            styled += weight
    return total > 0 and styled * 2 > total


def read_pdf_pages(pdf_path: Path | str) -> Iterator[Page]:
    """Extract each page's lines, with styling, in reading order."""
    import pymupdf

    with pymupdf.open(pdf_path) as document:
        for index, page in enumerate(document, start=1):
            lines: list[TextLine] = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    text = "".join(span["text"] for span in spans)
                    if not text.strip():
                        continue
                    lines.append(
                        TextLine(
                            text=text,
                            bold=_styled_majority(spans, BOLD_FLAG),
                            italic=_styled_majority(spans, ITALIC_FLAG),
                        )
                    )
            yield Page(number=index, lines=lines, pdf_number=index)


def chunk_text_pages(
    pages: Sequence[Page],
    *,
    revision: str = "Rev.11",
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    """Chunk already-extracted pages. The PDF-free path, used by the tests."""
    return sections_to_chunks(
        split_sections(clean_pages(pages)),
        revision=revision,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )


def chunk_pdf(
    pdf_path: Path | str,
    *,
    revision: str = "Rev.11",
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    """Chunk the Purple Book PDF by its own section numbering."""
    pages = list(read_pdf_pages(pdf_path))
    if not pages:
        raise ValueError(f"{pdf_path}: no pages could be read")
    return chunk_text_pages(
        pages, revision=revision, max_tokens=max_tokens, overlap_tokens=overlap_tokens
    )
