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
needs none at all. Optional is not silent, though — :meth:`Grounding.describe` is recorded in
the run manifest and printed in the Markdown header, so a reader can always tell whether the
sheet was written with the book open or from memory.

Two things can be absent, and they degrade the same way. The chunk file and the vector store
are the index; the embedding model is a separate download that fastembed fetches on first use
and caches in the system temporary directory, so it can disappear without the index doing so.
:func:`default_grounding` probes both before a run starts, and a failure of either leaves the
agents with no passages rather than failing the run.
"""

import atexit
import contextlib
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from sds_agent.models import HazardClass, MixtureClassification
from sds_agent.rag.chapters import HAZARD_CLASS_CHAPTERS, chapter_for_hazard_class

ANNEX_4_PREFIX = "A4.3"
"""Annex 4 Section 3 is the guidance on what each SDS section must contain."""

CHUNKS_PER_HAZARD = 2
"""Passages retrieved per hazard class. Enough to ground prose, few enough to stay readable."""

EMBEDDING_PROBE = "classification criteria"
"""A throwaway query, used only to find out whether the embedding model can be loaded.

Loading it is a download on a machine that has never run a search. Doing it once up front is
what lets a missing model be reported in the manifest like a missing index, instead of raising
from inside an agent half way through a run.
"""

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


NO_INDEX_REASON = "index not built"
"""Why grounding is off on a machine that has never run ``scripts/build_rag_index.py``."""


@dataclass
class Grounding:
    """Retrieves the passages one agent may write from.

    ``retriever`` is injected. Left as None, grounding returns nothing rather than failing,
    which is what lets the whole system run on a machine that has never built the index.
    ``unavailable_reason`` says why there is none, so the absence can be reported rather than
    merely observed.
    """

    retriever: Any = None
    chunks_per_hazard: int = CHUNKS_PER_HAZARD
    unavailable_reason: str | None = None
    """Why there is no retriever. Only read when ``retriever`` is None."""

    _annex_4: dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Resolve the Annex 4 id for each SDS section from the parsed index."""
        if self.retriever is not None:
            self._annex_4 = self._resolve_annex_4()
        elif self.unavailable_reason is None:
            self.unavailable_reason = NO_INDEX_REASON

    # ----------------------------------------------------------------------------------
    # Reporting
    # ----------------------------------------------------------------------------------

    @property
    def available(self) -> bool:
        """Whether there are passages to retrieve at all."""
        return self.retriever is not None

    @property
    def chunk_count(self) -> int:
        """How many passages the index holds."""
        if self.retriever is None:
            return 0
        return len(self.retriever.index.chunks)

    def describe(self) -> str:
        """The grounding state, as the manifest and the Markdown header record it.

        One line, always present. A sheet written with no passages behind it reads exactly
        like one written with them, so the only place the difference can live is here.
        """
        if self.retriever is None:
            return f"none, {self.unavailable_reason or NO_INDEX_REASON}"
        return f"Purple Book index ({self.chunk_count} chunks)"

    def close(self) -> None:
        """Release the vector store this grounding holds open.

        An on-disk Qdrant store is locked by the client that opened it, so a second open in
        the same process is refused. A long-running server that reloads grounding — because
        the index was built after it started — has to close the old client before the new one
        can take the lock. Closing is idempotent and never raises: a store that is already
        shut, or was never opened, is not a problem for the caller.
        """
        client = getattr(getattr(self.retriever, "index", None), "client", None)
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()

    def degrade(self, reason: str) -> None:
        """Drop the retriever mid-run, recording why.

        Retrieval failing is not worth failing a run for — the document is still produced from
        the rule engine's own results — but it must not be mistaken for a run that had the
        book open. After this, ``describe`` says grounding was off and names the cause.
        """
        self.retriever = None
        self._annex_4 = {}
        self.unavailable_reason = reason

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
            try:
                results = self.retriever.search(query, k=self.chunks_per_hazard, chapter=chapter)
            except Exception as error:  # noqa: BLE001 - any retrieval failure degrades the run
                # Embedding a query loads a model that fastembed caches in the system
                # temporary directory, so it can vanish between runs and take the network
                # with it. That is the same situation as an unbuilt index, and is handled the
                # same way: no passages, said out loud, and the run finishes.
                self.degrade(f"retrieval failed: {type(error).__name__}: {error}")
                return []
            for result in results:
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


def _close_at_exit(client: Any) -> None:
    """Close the vector store before the interpreter tears itself down.

    An on-disk Qdrant client closes itself in ``__del__``, which during shutdown runs after
    the import system is gone and prints an ``ImportError`` traceback that has nothing to do
    with the run. Closing it on the way out keeps that off a user's terminal.
    """

    def close() -> None:
        """Close the client, ignoring a store that is already shut."""
        with contextlib.suppress(Exception):
            client.close()

    atexit.register(close)


@lru_cache(maxsize=1)
def default_grounding() -> Grounding:
    """Grounding backed by the built index, or empty grounding when it is absent.

    Cached for the life of the process, for two reasons. The on-disk Qdrant store is held open
    by the client that opened it, so a second open in the same process is refused; and loading
    the chunk file and the embedding model takes seconds, which a run generating six documents
    would otherwise pay six times.

    Both halves are checked here rather than on first use: a missing index and a missing
    embedding model both come back as grounding that is off and says why.
    """
    try:
        from sds_agent.rag.index import RagIndexError, load_index
        from sds_agent.rag.retriever import Retriever
    except ImportError as error:  # pragma: no cover - the dependencies are not optional
        return Grounding(
            retriever=None, unavailable_reason=f"retrieval dependencies unavailable ({error})"
        )

    try:
        index = load_index()
    except RagIndexError:
        return Grounding(retriever=None, unavailable_reason=NO_INDEX_REASON)
    except OSError as error:
        return Grounding(retriever=None, unavailable_reason=f"index unreadable ({error})")

    _close_at_exit(index.client)
    grounding = Grounding(retriever=Retriever(index=index))
    try:
        grounding.retriever.search(EMBEDDING_PROBE, k=1)
    except Exception as error:  # noqa: BLE001 - the model download is the usual cause
        grounding.degrade(
            f"embedding model {index.embedding_model} unavailable ({type(error).__name__}: {error})"
        )
    return grounding


def reload_default_grounding() -> Grounding:
    """Load the index again, replacing whatever is cached.

    ``default_grounding`` is cached for the life of the process, which is right for the CLI —
    one process, one run — and wrong for a server: a server started before
    ``scripts/build_rag_index.py`` ran would answer "none, index not built" for as long as it
    stayed up, and every document it produced would say so, even after the index appeared.

    The old store is closed **before** the new one is opened, not after. Qdrant's on-disk mode
    locks the directory, so opening a second client while the first still holds it fails — a
    reload that tried to be careful by keeping the old one until the new one succeeded would
    fail every time.
    """
    current = default_grounding()
    default_grounding.cache_clear()
    current.close()
    return default_grounding()


__all__ = [
    "ANNEX_4_PREFIX",
    "CHUNKS_PER_HAZARD",
    "EMBEDDING_PROBE",
    "NO_INDEX_REASON",
    "SECTION_QUERIES",
    "Grounding",
    "GroundingChunk",
    "chapter_for_hazard_class",
    "default_grounding",
    "reload_default_grounding",
]
