"""Which Purple Book chapter sets the criteria for a hazard class.

An agent writing an SDS section already knows the hazard class it is writing about, so it
knows the chapter too. Passing that chapter to :meth:`Retriever.search` keeps retrieval inside
the provisions that can answer the question, instead of letting the annexes — which are over
half the book, and over half of that aquatic guidance — answer with commentary.

The mapping is taken from the document, not from memory: Annex 3's matrix of precautionary
statements heads each of its blocks with a hazard class and the chapter it belongs to, in the
form ``SKIN CORROSION/IRRITATION`` over ``(CHAPTER 3.2)``. All thirty-two block headings are in
the parsed index, and every hazard class this system classifies appears among them.
"""

from sds_agent.models.hazard import HazardClass

HAZARD_CLASS_CHAPTERS: dict[HazardClass, str] = {
    # Part 2, physical hazards
    HazardClass.FLAMMABLE_LIQUID: "2.6",
    HazardClass.OXIDISING_LIQUID: "2.13",
    HazardClass.CORROSIVE_TO_METALS: "2.16",
    # Part 3, health hazards. All three acute toxicity routes share one chapter: the document
    # heads them as separate matrix blocks, each referring to chapter 3.1.
    HazardClass.ACUTE_TOXICITY_ORAL: "3.1",
    HazardClass.ACUTE_TOXICITY_DERMAL: "3.1",
    HazardClass.ACUTE_TOXICITY_INHALATION: "3.1",
    HazardClass.SKIN_CORROSION_IRRITATION: "3.2",
    HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION: "3.3",
    # Respiratory and skin sensitisation likewise share chapter 3.4.
    HazardClass.RESPIRATORY_SENSITISATION: "3.4",
    HazardClass.SKIN_SENSITISATION: "3.4",
    HazardClass.GERM_CELL_MUTAGENICITY: "3.5",
    HazardClass.CARCINOGENICITY: "3.6",
    HazardClass.REPRODUCTIVE_TOXICITY: "3.7",
    HazardClass.STOT_SINGLE_EXPOSURE: "3.8",
    HazardClass.STOT_REPEATED_EXPOSURE: "3.9",
    HazardClass.ASPIRATION_HAZARD: "3.10",
    # Part 4, environmental hazards. Short-term and long-term aquatic hazards are separate
    # matrix blocks in the annex but one chapter in the body.
    HazardClass.AQUATIC_ACUTE: "4.1",
    HazardClass.AQUATIC_CHRONIC: "4.1",
}
"""The chapter whose criteria decide each hazard class.

Several classes share a chapter, and no class is split across two, so this is a lookup rather
than anything to compute.
"""


def chapter_for_hazard_class(hazard_class: HazardClass) -> str:
    """The Purple Book chapter that sets the criteria for one hazard class.

    The returned value is a chapter as the chunker labels it, so it can be passed straight to
    ``Retriever.search(..., chapter=...)``::

        retriever.search(question, chapter=chapter_for_hazard_class(HazardClass.CARCINOGENICITY))

    Raises:
        KeyError: if the hazard class has no chapter recorded. Every member of
            :class:`HazardClass` has one, and a test holds the mapping exhaustive, so this can
            only happen for a class added without its chapter.
    """
    try:
        return HAZARD_CLASS_CHAPTERS[hazard_class]
    except KeyError:
        raise KeyError(
            f"no Purple Book chapter recorded for hazard class {hazard_class!r}; "
            "add it to HAZARD_CLASS_CHAPTERS"
        ) from None
