"""The Purple Book passages an agent is allowed to write from.

Two kinds of grounding, for two different questions:

* **What belongs in this SDS section?** Annex 4 says, section by section. The id is resolved
  from the parsed index rather than written down here, because the chunker drops a heading with
  no body of its own — Annex 4's Sections 11, 12 and 13 are exactly that, so ``A4.3.11``
  does not exist as a passage while ``A4.3.11.1`` does. Looking it up means the agent cites a
  passage that is really there.
* **What does the GHS say about this hazard?** Chapter by chapter, scoped with
  ``chapter_for_hazard_class`` so a question about skin corrosion is answered from Chapter 3.2
  and not from Annex 9's aquatic commentary.

Retrieval is optional. The index is built locally and git-ignored, so a run without it still
produces a document: the agent simply has fewer passages to cite, and the template provider
needs none at all.
"""

from dataclasses import dataclass, field
from typing import Any

from sds_agent.models import HazardClass, MixtureClassification
from sds_agent.rag.chapters import HAZARD_CLASS_CHAPTERS, chapter_for_hazard_class

ANNEX_4_PREFIX = "A4.3"
"""Annex 4 Section 3 is the guidance on what each SDS section must contain."""

CHUNKS_PER_HAZARD = 2
"""Passages retrieved per hazard class. Enough to ground prose, few enough to stay readable."""

SECTION_QUERIES: dict[int, str] = {
    4: "first aid measures after inhalation skin contact eye contact ingestion",
    5: "fire fighting measures extinguishing media hazardous combustion products",
    6: "accidental release personal precautions containment and cleaning up a spillage",
    7: "precautions for safe handling and conditions for safe storage incompatibilities",
    8: "exposure controls engineering controls and personal protective equipment",
    10: "stability and reactivity conditions to avoid hazardous decomposition products",
    11: "toxicological information health effects routes of exposure symptoms",
    12: "ecological information ecotoxicity persistence bioaccumulation mobility",
    13: "disposal of the product and contaminated packaging",
}
"""What to ask the index for, per SDS section. Phrased as the book phrases it, not as a label."""


@dataclass
class GroundingChunk:
    """One passage offered to the LLM, with the id it must cite it by."""

    chunk_id: str
    citation: str
    section_id: str
    title: str
    text: str

    def as_prompt_block(self) -> str:
        """How the passage appears in the prompt."""
        heading = f"[{self.chunk_id}] {self.section_id}"
        if self.title:
            heading = f"{heading} — {self.title}"
        return f"{heading}\n  cite as: {self.citation}\n  {' '.join(self.text.split())}"


@dataclass
class Grounding:
    """Retrieves the passages one agent may write from.

    ``retriever`` is injected. Left as None, grounding returns nothing rather than failing,
    which is what lets the whole system run on a machine that has never built the index.
    """

    retriever: Any = None
    chunks_per_hazard: int = CHUNKS_PER_HAZARD
    _annex_4: dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Resolve the Annex 4 id for each SDS section from the parsed index."""
        if self.retriever is not None:
            self._annex_4 = self._resolve_annex_4()

    def _resolve_annex_4(self) -> dict[int, str]:
        """The Annex 4 section id that describes each SDS section, as the index holds it.

        Prefers ``A4.3.{n}``; where that heading carries no body of its own, takes its
        lowest-numbered child, which is the first paragraph of the same guidance.
        """
        available = {chunk.section_id for chunk in self.retriever.index.chunks}
        resolved: dict[int, str] = {}
        for number in range(1, 17):
            parent = f"{ANNEX_4_PREFIX}.{number}"
            if parent in available:
                resolved[number] = parent
                continue
            children = sorted(
                (section_id for section_id in available if section_id.startswith(f"{parent}.")),
                key=_id_sort_key,
            )
            if children:
                resolved[number] = children[0]
        return resolved

    @property
    def annex_4_sections(self) -> dict[int, str]:
        """Which Annex 4 id grounds each SDS section, for reporting and tests."""
        return dict(self._annex_4)

    def annex_4_guidance(self, section: int) -> GroundingChunk | None:
        """Annex 4's guidance on one SDS section."""
        section_id = self._annex_4.get(section)
        if section_id is None or self.retriever is None:
            return None
        chunk = self.retriever.get_section(section_id)
        if chunk is None:
            return None
        return GroundingChunk(
            chunk_id=chunk.chunk_id,
            citation=chunk.citation,
            section_id=chunk.section_id,
            title=chunk.section_title,
            text=chunk.text,
        )

    def hazard_passages(
        self, classification: MixtureClassification, section: int
    ) -> list[GroundingChunk]:
        """Passages about each classified hazard, scoped to that hazard's own chapter."""
        if self.retriever is None:
            return []
        query = SECTION_QUERIES.get(section)
        if query is None:
            return []
        found: list[GroundingChunk] = []
        seen: set[str] = set()
        for hazard_class in _classified_classes(classification):
            chapter = HAZARD_CLASS_CHAPTERS.get(hazard_class)
            if chapter is None:
                continue
            for result in self.retriever.search(query, k=self.chunks_per_hazard, chapter=chapter):
                chunk = result.chunk
                if chunk.chunk_id in seen:
                    continue
                seen.add(chunk.chunk_id)
                found.append(
                    GroundingChunk(
                        chunk_id=chunk.chunk_id,
                        citation=chunk.citation,
                        section_id=chunk.section_id,
                        title=chunk.section_title,
                        text=chunk.text,
                    )
                )
        return found

    def for_sections(
        self, classification: MixtureClassification, sections: tuple[int, ...]
    ) -> list[GroundingChunk]:
        """Every passage one agent may cite, deduplicated across its sections."""
        collected: dict[str, GroundingChunk] = {}
        for section in sections:
            guidance = self.annex_4_guidance(section)
            if guidance is not None:
                collected.setdefault(guidance.chunk_id, guidance)
            for chunk in self.hazard_passages(classification, section):
                collected.setdefault(chunk.chunk_id, chunk)
        return list(collected.values())


def _classified_classes(classification: MixtureClassification) -> list[HazardClass]:
    """The hazard classes the mixture is actually classified for, in a stable order."""
    seen: list[HazardClass] = []
    for hazard in classification.hazards:
        if hazard.hazard_class not in seen:
            seen.append(hazard.hazard_class)
    return seen


def _id_sort_key(section_id: str) -> tuple[int, ...]:
    """Sort ``A4.3.11.2`` before ``A4.3.11.10``, which a string sort would not."""
    return tuple(int(part) for part in section_id.split(".") if part.isdigit())


def default_grounding() -> Grounding:
    """Grounding backed by the built index, or empty grounding when it is absent."""
    try:
        from sds_agent.rag.index import RagIndexError, load_index
        from sds_agent.rag.retriever import Retriever

        return Grounding(retriever=Retriever(index=load_index()))
    except (ImportError, RagIndexError, OSError):
        return Grounding(retriever=None)


__all__ = [
    "ANNEX_4_PREFIX",
    "CHUNKS_PER_HAZARD",
    "SECTION_QUERIES",
    "Grounding",
    "GroundingChunk",
    "chapter_for_hazard_class",
    "default_grounding",
]
