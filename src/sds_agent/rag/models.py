"""Chunks of the UN GHS Purple Book, and what retrieval returns.

A chunk is one numbered GHS section, or a slice of a long one. Every chunk knows where it came
from, so an agent can cite the provision rather than paraphrasing it unattributed.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_REVISION = "Rev.11"
CITATION_TEMPLATE = "UN GHS {revision} {where}§{section_id}, p. {pages}"
TABLE_CITATION_TEMPLATE = "UN GHS {revision} {where}{section_id}, p. {pages}"
ANNEX_PREFIX = "Annex {annex} "

SECTION_ID_PATTERN = r"^(?:Table\s+)?(?:[A-Z]?\d+(?:\.\d+)*|A\d+(?:\.\d+)*)[a-z]?$"


class Chunk(BaseModel):
    """One retrievable passage of the Purple Book."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    revision: str = DEFAULT_REVISION
    chapter: str
    """The chapter the section belongs to, e.g. ``3.2`` or ``A3``."""

    section_id: str
    """The GHS section number, e.g. ``3.2.3.3``, ``A3.2.1`` or ``Table 3.2.3``."""

    section_title: str = ""
    page_start: int
    page_end: int
    text: str
    is_table: bool = False
    part: str = ""
    """Which part of the book the chunk sits in, e.g. ``Chapter 3`` or ``Annexes``."""

    annex: int | None = None
    """Which annex the passage is in, when it is in one.

    Annex 9 numbers its own sections ``3.3.2`` and so on, which collides with Chapter 3.3 in
    the body. The annex number is what tells the two apart, in the chunk id and the citation.
    """

    pdf_page_start: int | None = None
    pdf_page_end: int | None = None
    """Where the passage sits in the PDF file, which is not the page the book prints.

    Printed page 135 is the 141st page of the Rev. 11 file. Citations use the printed number;
    these are kept so the passage can be found in the file itself.
    """

    @property
    def pages(self) -> str:
        """The page range as it should read in a citation."""
        if self.page_end != self.page_start:
            return f"{self.page_start}-{self.page_end}"
        return str(self.page_start)

    @property
    def citation(self) -> str:
        """How an agent must cite this passage.

        A numbered provision takes the section sign; a table is named rather than sectioned;
        a passage inside an annex names the annex, because the annexes renumber from scratch::

            UN GHS Rev.11 §3.2.3.3, p. 135
            UN GHS Rev.11 Table 3.2.3, p. 136
            UN GHS Rev.11 Annex 9 §3.3.2, p. 537
        """
        template = TABLE_CITATION_TEMPLATE if self.is_table else CITATION_TEMPLATE
        bare_id = re.sub(r"^(?:Table|Figure)\s+", "", self.section_id)
        where = ""
        if self.annex is not None and not bare_id.upper().startswith("A"):
            where = ANNEX_PREFIX.format(annex=self.annex)
        return template.format(
            revision=self.revision,
            where=where,
            section_id=self.section_id,
            pages=self.pages,
        )

    @property
    def heading(self) -> str:
        """The chunk's heading: its section number and, where it has one, its title."""
        return f"{self.section_id} {self.section_title}".strip()

    @property
    def token_estimate(self) -> int:
        """A rough token count, used only for splitting decisions."""
        return estimate_tokens(self.text)


class RetrievedChunk(BaseModel):
    """A chunk as retrieval returned it."""

    model_config = ConfigDict(extra="forbid")

    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
    retriever: Literal["dense", "bm25", "hybrid"] = "hybrid"

    @property
    def citation(self) -> str:
        """The underlying chunk's citation."""
        return self.chunk.citation


def estimate_tokens(text: str) -> int:
    """Estimate tokens as words plus a margin for punctuation and numbers.

    The chunker only needs a consistent measure to decide where to split, not an exact count
    from a specific tokeniser.
    """
    words = len(re.findall(r"\S+", text))
    return int(words * 1.3) + 1
