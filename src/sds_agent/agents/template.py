"""Prose built from the GHS statements themselves, with no model involved.

This is what makes the system usable with no API key, and it is not a degraded mode in any
important sense: a precautionary statement is already the agreed wording for its hazard,
selected by rule, and citing Annex 3 for it is a stronger citation than anything a model
produces. What it cannot do is join statements into flowing text or describe an effect that no
statement covers, so fields with nothing behind them say so.

Every field here is traceable to a code the rule engine selected. Nothing is paraphrased.
"""

import re

from sds_agent.agents.outputs import (
    EmergencyResponseOutput,
    HandlingExposureOutput,
    ProseField,
    ToxEcoRegOutput,
)
from sds_agent.agents.statements import (
    disposal_statements,
    fire_statements,
    first_aid_statements,
    prevention_statements,
    spill_statements,
    storage_statements,
)
from sds_agent.models import LabelElements, MixtureClassification, Statement

NO_DATA = "No data available."
"""What a field says when no statement and no retrieved passage covers it."""

ROUTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "inhalation": ("inhaled", "inhalation", "fresh air", "breathing"),
    "skin_contact": ("skin", "clothing", "shower", "wash"),
    "eye_contact": ("eye", "eyes", "contact lenses", "rinse"),
    "ingestion": ("swallowed", "mouth", "rinse mouth", "vomiting", "ingest"),
}
"""Words that place a first-aid statement with a route of exposure.

Annex 3 writes the route into the statement — "IF INHALED:", "IF IN EYES:" — so matching the
text is reading the statement's own scope, not guessing at it.
"""

MEDICAL_KEYWORDS = ("medical", "doctor", "physician", "poison center", "poison centre")
"""Words marking a statement as an instruction to get professional help."""


BRACKETED_RE = re.compile(r"\s*\[[^\]]*\]")
"""An optional part the supplier may keep or drop: ``Wash hands [and ...] thoroughly``.

Annex 3 brackets text that is conditional on the product or the setting. A generated sheet
cannot decide those conditions, so the bracket is dropped and the instruction that remains
stands on its own.
"""

SLASH_ELLIPSIS_RE = re.compile(r"/\s*\.{3,}")
"""A trailing alternative the supplier must complete: ``plenty of water/...``."""

BARE_ELLIPSIS_RE = re.compile(r"\s*\.{3,}")
"""A blank the supplier must fill: ``Keep diluted with ...``."""

SPACE_BEFORE_PUNCTUATION_RE = re.compile(r"\s+([.,;:])")
REPEATED_SPACE_RE = re.compile(r"[ \t]{2,}")

TERMINAL_PUNCTUATION = ".!?"
"""Marks that end a sentence, so nothing need be added after one."""

CLAUSE_PUNCTUATION = ":;,"
"""Marks that end a clause rather than a sentence.

A statement ending in one is left alone: fourteen precautionary statements are a bare route
marker — ``IF SWALLOWED:``, ``IF ON SKIN:`` — and appending a full stop to a colon would be
wrong. The statement that follows continues the sentence the colon opened.
"""


def display_text(text: str) -> str:
    """One statement as a safety data sheet should print it.

    Annex 3 writes its statements with notation for the supplier to resolve: a bracketed
    optional part, a ``/...`` alternative, a ``...`` blank. Left in, they read as corrupted
    text; filled in, they would be invented. So they are removed, for display only.

    Nothing upstream changes. ``ghs_codes.json`` keeps each statement exactly as published, and
    the citation still points at the statement itself, so a reviewer comparing the sheet
    against Annex 3 can see what was dropped.
    """
    cleaned = text.replace("\u2026", "...")
    cleaned = BRACKETED_RE.sub("", cleaned)
    cleaned = SLASH_ELLIPSIS_RE.sub("", cleaned)
    cleaned = BARE_ELLIPSIS_RE.sub("", cleaned)
    cleaned = SPACE_BEFORE_PUNCTUATION_RE.sub(r"\1", cleaned)
    cleaned = REPEATED_SPACE_RE.sub(" ", cleaned).strip()
    if cleaned and cleaned[-1] not in TERMINAL_PUNCTUATION + CLAUSE_PUNCTUATION:
        cleaned += "."
    return cleaned


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
"""Split after a sentence-ending mark.

Safe on this table: no statement contains an abbreviation or a decimal number, so a full stop
only ever ends a sentence. Worth re-checking if the statement source ever changes.
"""


def deduplicate_sentences(text: str) -> str:
    """Drop sentences that repeat earlier ones in the same field, keeping the first.

    Statements overlap by design — P264 is "Wash hands thoroughly after handling." and
    P264+P265 is that same sentence plus "Do not touch eyes." — so a field built from both
    said it twice. Matching ignores case and spacing, because the repeat is the same
    instruction however it happens to be written.

    Only the wording is affected. The field still cites every statement it was built from: a
    sentence dropped here is one another citation already covers, not a statement being
    dismissed.
    """
    kept: list[str] = []
    seen: set[str] = set()
    for sentence in SENTENCE_SPLIT_RE.split(text):
        stripped = sentence.strip()
        if not stripped:
            continue
        key = " ".join(stripped.split()).casefold()
        if key in seen:
            continue
        seen.add(key)
        kept.append(stripped)
    return " ".join(kept)


def join_statements(texts: list[str]) -> str:
    """Several statements as one field, each ending a sentence of its own.

    Without this they ran together — "Causes skin irritation Causes serious eye irritation" —
    which reads as one garbled sentence instead of two findings.

    The separator is a single space because :func:`display_text` has already given every piece
    its own closing punctuation, which is where the sentence break actually comes from.
    Sentences that repeat within the field are then dropped.
    """
    pieces = [cleaned for text in texts if (cleaned := display_text(text))]
    return deduplicate_sentences(" ".join(pieces))


def _render(statements: list[Statement]) -> str:
    """The statements as one piece of text, in code order, each its own sentence.

    No de-duplication here: ``join_statements`` does it per sentence, which catches a repeat
    between two statements that only partly overlap as well as two identical ones.
    """
    return join_statements([statement.text for statement in statements])


def _field(statements: list[Statement], fallback: str = NO_DATA) -> ProseField:
    """A prose field from statements, citing each by its code."""
    if not statements:
        return ProseField(text=fallback, citation_ids=[])
    return ProseField(
        text=_render(statements),
        citation_ids=[statement.code for statement in statements],
    )


def _matching(statements: list[Statement], keywords: tuple[str, ...]) -> list[Statement]:
    """Statements whose text mentions any of the keywords."""
    return [
        statement
        for statement in statements
        if any(keyword in statement.text.casefold() for keyword in keywords)
    ]


def emergency_response_output(classification: MixtureClassification) -> EmergencyResponseOutput:
    """Sections 4 to 6 from the response precautionary statements."""
    label: LabelElements = classification.label
    first_aid = first_aid_statements(label)
    medical = _matching(first_aid, MEDICAL_KEYWORDS)

    def route(name: str) -> ProseField:
        """The first-aid statements for one route of exposure."""
        return _field(_matching(first_aid, ROUTE_KEYWORDS[name]))

    hazard_text = join_statements([statement.text for statement in label.hazard_statements])
    symptoms = (
        ProseField(
            text=f"Effects to expect from the classified hazards: {hazard_text}",
            citation_ids=[statement.code for statement in label.hazard_statements],
        )
        if hazard_text
        else ProseField(text=NO_DATA, citation_ids=[])
    )

    return EmergencyResponseOutput(
        inhalation=route("inhalation"),
        skin_contact=route("skin_contact"),
        eye_contact=route("eye_contact"),
        ingestion=route("ingestion"),
        symptoms_and_effects=symptoms,
        immediate_medical_attention=_field(medical),
        suitable_media=_field(fire_statements(label)),
        unsuitable_media=ProseField(text=NO_DATA, citation_ids=[]),
        specific_hazards=symptoms.model_copy(),
        protective_equipment=_field(
            _matching(prevention_statements(label), ("protective", "gloves", "face", "eye"))
        ),
        personal_precautions=_field(
            _matching(prevention_statements(label), ("avoid", "do not", "wear", "use only"))
        ),
        environmental_precautions=_field(
            _matching(prevention_statements(label), ("environment", "release", "sewer"))
        ),
        containment_and_cleanup=_field(spill_statements(label)),
    )


def handling_exposure_output(classification: MixtureClassification) -> HandlingExposureOutput:
    """Sections 7, 8 and 10 from the prevention and storage statements."""
    label: LabelElements = classification.label
    prevention = prevention_statements(label)
    storage = storage_statements(label)

    return HandlingExposureOutput(
        safe_handling=_field(prevention),
        storage_conditions=_field(storage),
        incompatibilities=_field(
            _matching(
                [*prevention, *storage],
                ("keep away", "incompatible", "combustible", "reducing", "oxidi"),
            )
        ),
        engineering_controls=_field(
            _matching(prevention, ("ventilat", "outdoors", "well-ventilated", "dust", "vapour"))
        ),
        eye_protection=_field(_matching(prevention, ("eye", "face"))),
        skin_protection=_field(_matching(prevention, ("glove", "skin", "protective clothing"))),
        respiratory_protection=_field(
            _matching(prevention, ("respiratory", "breathe", "breathing", "mist", "spray"))
        ),
        reactivity=ProseField(text=NO_DATA, citation_ids=[]),
        chemical_stability=ProseField(text=NO_DATA, citation_ids=[]),
        hazardous_reactions=ProseField(text=NO_DATA, citation_ids=[]),
        conditions_to_avoid=_field(
            _matching([*prevention, *storage], ("heat", "spark", "flame", "cool", "temperature"))
        ),
        incompatible_materials=_field(
            _matching([*prevention, *storage], ("keep away", "incompatible", "reducing"))
        ),
        decomposition_products=ProseField(text=NO_DATA, citation_ids=[]),
    )


AQUATIC_H_CODE_PREFIX = "H4"
"""Hazard statements for the aquatic environment are the H4xx series.

An aquatic hazard statement *is* a statement about ecotoxicity — "Very toxic to aquatic life"
— so Section 12 can be written from the label rather than left blank for want of a measured
L(E)C50. It says less than a test report, and it says it with a citation.
"""


def aquatic_statements(label: LabelElements) -> list[Statement]:
    """The label's aquatic hazard statements, in code order."""
    return [
        statement
        for statement in label.hazard_statements
        if statement.code.startswith(AQUATIC_H_CODE_PREFIX)
    ]


def tox_eco_reg_output(classification: MixtureClassification) -> ToxEcoRegOutput:
    """Sections 11 to 13. Toxicological summaries come from the hazard statements."""
    label: LabelElements = classification.label
    summaries = [
        ProseField(text=display_text(statement.text), citation_ids=[statement.code])
        for statement in label.hazard_statements
        if statement.text.strip()
    ]
    return ToxEcoRegOutput(
        toxicological_summaries=summaries,
        ecotoxicity=_field(aquatic_statements(label)),
        persistence_degradability=ProseField(text=NO_DATA, citation_ids=[]),
        bioaccumulation=ProseField(text=NO_DATA, citation_ids=[]),
        mobility=ProseField(text=NO_DATA, citation_ids=[]),
        other_effects=ProseField(text=NO_DATA, citation_ids=[]),
        disposal_methods=_field(disposal_statements(label)),
    )


TEMPLATE_BUILDERS = {
    "emergency_response": emergency_response_output,
    "handling_exposure": handling_exposure_output,
    "tox_eco_reg": tox_eco_reg_output,
}
"""The template output builder for each agent."""
