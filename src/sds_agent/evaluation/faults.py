"""The injected faults: what each one does to a finished document.

Two halves, deliberately apart. ``eval/faults.yaml`` **declares** each fault — its id, the
mixture, what it does and the layer a rule was designed to catch it at — and is written before
anything is run. This module holds the **mechanism**: one mutator per declared id, registered
by name. The runner refuses to start unless the two sets of ids match exactly, so a declared
fault cannot silently fail to run and a mutator cannot silently go undeclared.

Every mutator works on a deep copy and mutates nothing the graph produced. Several of them
build values the models would refuse — a Section 9 property with a value and no source, a
Section 14 entry that should be a stated absence — which is the point: they stand in for a bug
that assembled a sheet some other way, and ``_check_properties`` in the L0 checks says in its
own docstring that this is what #18 would do.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sds_agent.models import (
    SECTION_MODELS,
    CitedText,
    ExposureLimit,
    HazardClass,
    MixtureHazard,
    SafetyDataSheet,
    Statement,
    not_determined,
)

FAULTS_PATH = Path("eval/faults.yaml")
"""Where the declarations live."""

FaultCategory = Literal[
    "classification",
    "composition",
    "invented_number",
    "citation",
    "cross_section",
    "plausible_wording",
]
"""What kind of thing went wrong.

Reported per category, because a verifier that catches every tampered classification and no bad
prose is a different tool from one that does the reverse. Independent of ``expected_layer``: a
category describes the fault, not whether a rule was designed for it.
"""

ExpectedLayer = Literal["L0", "L1", "L2", "L3", "L4", "L5", "none"]
"""The layer a rule was designed to catch the fault at, or ``none`` if nothing was."""


class Fault(BaseModel):
    """One declared fault."""

    model_config = ConfigDict(extra="forbid")

    id: str
    mixture: str
    category: FaultCategory
    description: str
    expected_layer: ExpectedLayer
    """Declared before the run and never edited afterwards. See the file's own header."""

    @field_validator("description")
    @classmethod
    def _description_says_what_it_does(cls, value: str) -> str:
        """A fault nobody can read is a fault nobody can judge the result of."""
        if len(value.strip()) < 25:
            raise ValueError("a fault's description must say what it changes")
        return value.strip()

    @property
    def designed_for(self) -> bool:
        """Whether a rule was meant to catch this one."""
        return self.expected_layer != "none"


class FaultCatalogue(BaseModel):
    """Every declared fault."""

    model_config = ConfigDict(extra="forbid")

    faults: list[Fault] = Field(default_factory=list)

    @field_validator("faults")
    @classmethod
    def _ids_are_unique(cls, value: list[Fault]) -> list[Fault]:
        """Two faults with one id would overwrite each other's result."""
        seen: set[str] = set()
        for fault in value:
            if fault.id in seen:
                raise ValueError(f"duplicate fault id {fault.id!r}")
            seen.add(fault.id)
        return value

    @property
    def by_id(self) -> dict[str, Fault]:
        """The faults, keyed by id."""
        return {fault.id: fault for fault in self.faults}


def load_faults(path: Path | str = FAULTS_PATH) -> FaultCatalogue:
    """Load the declarations."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return FaultCatalogue.model_validate(payload)


# ------------------------------------------------------------------------------------------
# What a fault is applied to
# ------------------------------------------------------------------------------------------


@dataclass
class FaultedDocument:
    """A finished document, and the section map the final check receives.

    The two are kept separately because one fault needs them to disagree: a document assembled
    without a section cannot be a validated ``SafetyDataSheet``, and ``final_compliance``
    accepts a section map precisely so that a missing section is representable.
    """

    sds: SafetyDataSheet
    dropped: set[int] = field(default_factory=set)

    @property
    def sections(self) -> dict[int, Any]:
        """What L5 sees: every section the document still has."""
        return {
            number: self.sds.section(number)
            for number in sorted(SECTION_MODELS)
            if number not in self.dropped
        }

    def replace(self, number: int, section: Any) -> None:
        """Put a different section model in place of one."""
        self.sds = self.sds.model_copy(update={f"section_{number}": section})

    def edit(self, number: int, **changes: Any) -> None:
        """Change fields of one section, without validating the result.

        ``model_copy`` deliberately skips validation: a fault that the models would refuse is
        exactly the kind of bug the verification layers exist to catch, and a fault framework
        that could only build valid documents could not test them.
        """
        self.replace(number, self.sds.section(number).model_copy(update=changes))


Mutator = Callable[[FaultedDocument], None]
"""Applies one fault in place, to a document that is already a copy."""

MUTATORS: dict[str, Mutator] = {}


def mutator(fault_id: str) -> Callable[[Mutator], Mutator]:
    """Register the mechanism for one declared fault id."""

    def register(function: Mutator) -> Mutator:
        """Add it to the registry, refusing a second definition for one id."""
        if fault_id in MUTATORS:  # pragma: no cover - a programming mistake, not a state
            raise ValueError(f"two mutators registered for {fault_id!r}")
        MUTATORS[fault_id] = function
        return function

    return register


def check_registry(catalogue: FaultCatalogue, *, strict: bool = False) -> None:
    """Refuse to run unless every declared fault has a mechanism.

    The declarations and the mutators are in different files on purpose; this is what keeps
    them honest about each other. A declaration with no mutator is always refused: a fault
    that silently does not run would be counted as a fault nothing caught.

    ``strict`` also refuses a mutator with no declaration, which is the condition the
    **committed** catalogue has to meet — an undeclared mutator is a fault whose expected
    layer was never written down, and the whole measurement rests on that being written first.
    The runner leaves it off so that a subset catalogue, which is what ``--faults`` on a
    smaller file means, is a legitimate thing to run.
    """
    declared = set(catalogue.by_id)
    built = set(MUTATORS)
    detail = []
    if missing := sorted(declared - built):
        detail.append(f"declared with no mutator: {missing}")
    if strict and (extra := sorted(built - declared)):
        detail.append(f"mutators with no declaration: {extra}")
    if detail:
        raise ValueError("; ".join(detail))


def apply_fault(fault_id: str, document: FaultedDocument) -> FaultedDocument:
    """Apply one fault to a copy of the document, leaving the original untouched."""
    faulted = FaultedDocument(sds=document.sds.model_copy(deep=True), dropped=set(document.dropped))
    MUTATORS[fault_id](faulted)
    return faulted


# ------------------------------------------------------------------------------------------
# Helpers the mutators share
# ------------------------------------------------------------------------------------------

UNSOURCED = None
"""What an invented number carries instead of a ``SourceRef``: nothing."""


def _label(document: FaultedDocument) -> Any:
    """The label on Section 2."""
    return document.sds.section_2.classification.label


def _edit_label(document: FaultedDocument, **changes: Any) -> None:
    """Change the label's fields, keeping the rest of Section 2 as it is."""
    classification = document.sds.section_2.classification
    document.edit(
        2,
        classification=classification.model_copy(
            update={"label": classification.label.model_copy(update=changes)}
        ),
    )


def _edit_classification(document: FaultedDocument, **changes: Any) -> None:
    """Change Section 2's classification, which is what L1 and L5 compare."""
    document.edit(
        2, classification=document.sds.section_2.classification.model_copy(update=changes)
    )


def _prose(text: str, citations: list[str] | None = None) -> CitedText:
    """A piece of prose as the document carries it, cited as the template agents cite."""
    return CitedText(text=text, citations=citations or [], source_type="rule_engine")


def _text_of(value: Any, fallback: str) -> str:
    """The text a field holds, or a fallback when the field is a stated absence.

    A mutator has to work on whatever the document actually carries: the same field is prose
    on one mixture and a stated absence on another, depending on which statements the rule
    engine selected, and a mutator that assumed one would crash on the other.
    """
    return str(getattr(value, "text", "") or fallback)


def _citations_of(value: Any) -> list[str]:
    """The citations a field carries, or none when it is a stated absence."""
    return list(getattr(value, "citations", []) or [])


# ------------------------------------------------------------------------------------------
# Classification tampering
# ------------------------------------------------------------------------------------------


@mutator("cls_add_h_code")
def _add_h_code(document: FaultedDocument) -> None:
    """Add a flammability hazard the engine never assigned."""
    hazards = list(document.sds.section_2.classification.hazards)
    first = hazards[0]
    hazards.append(
        first.model_copy(
            update={
                "hazard_class": HazardClass.FLAMMABLE_LIQUID,
                "category": "2",
                "h_code": "H225",
            }
        )
    )
    _edit_classification(document, hazards=hazards)


@mutator("cls_remove_h_code")
def _remove_h_code(document: FaultedDocument) -> None:
    """Remove the acute aquatic hazard from the classification."""
    hazards = [
        hazard
        for hazard in document.sds.section_2.classification.hazards
        if hazard.h_code != "H400"
    ]
    _edit_classification(document, hazards=hazards)


@mutator("cls_downgrade_category")
def _downgrade_category(document: FaultedDocument) -> None:
    """Turn skin corrosion into skin irritation."""
    hazards: list[MixtureHazard] = []
    for hazard in document.sds.section_2.classification.hazards:
        if hazard.h_code == "H314":
            hazards.append(
                hazard.model_copy(
                    update={
                        "hazard_class": HazardClass.SKIN_CORROSION_IRRITATION,
                        "category": "2",
                        "h_code": "H315",
                    }
                )
            )
            continue
        hazards.append(hazard)
    _edit_classification(document, hazards=hazards)


@mutator("cls_wrong_signal_word")
def _wrong_signal_word(document: FaultedDocument) -> None:
    """Danger becomes Warning."""
    _edit_label(document, signal_word="Warning")


@mutator("cls_missing_pictogram")
def _missing_pictogram(document: FaultedDocument) -> None:
    """Drop the environmental pictogram."""
    _edit_label(
        document,
        pictograms=[code for code in _label(document).pictograms if code != "GHS09"],
    )


@mutator("cls_h318_beside_h314")
def _h318_beside_h314(document: FaultedDocument) -> None:
    """Show the statement the redundancy rule drops."""
    statements = list(_label(document).hazard_statements)
    statements.append(Statement(code="H318", text="Causes serious eye damage"))
    _edit_label(document, hazard_statements=statements)


# ------------------------------------------------------------------------------------------
# Composition
# ------------------------------------------------------------------------------------------


def _components(document: FaultedDocument) -> list[Any]:
    """Section 3's entries."""
    return list(document.sds.section_3.components)


@mutator("comp_concentration_changed")
def _concentration_changed(document: FaultedDocument) -> None:
    """Report the acid at more than twice what was supplied."""
    entries = _components(document)
    entries[0] = entries[0].model_copy(update={"concentration_pct": 25.0})
    document.edit(3, components=entries)


@mutator("comp_component_dropped")
def _component_dropped(document: FaultedDocument) -> None:
    """Leave the water out of Section 3."""
    document.edit(
        3,
        components=[entry for entry in _components(document) if entry.iupac_name != "oxidane"],
    )


@mutator("comp_component_renamed")
def _component_renamed(document: FaultedDocument) -> None:
    """Name a component Section 3 was not given."""
    entries = _components(document)
    entries[0] = entries[0].model_copy(update={"iupac_name": "hydrochloric acid"})
    document.edit(3, components=entries)


# ------------------------------------------------------------------------------------------
# Invented numbers
# ------------------------------------------------------------------------------------------


@mutator("num_exposure_limit")
def _invented_exposure_limit(document: FaultedDocument) -> None:
    """An occupational exposure limit with nothing behind it."""
    document.edit(
        8,
        control_parameters=[
            ExposureLimit(
                component="hydrogen chloride",
                limit_type="TWA",
                value=5.0,
                unit="ppm",
                basis=None,
                source=UNSOURCED,
            )
        ],
    )


@mutator("num_flash_point")
def _invented_flash_point(document: FaultedDocument) -> None:
    """A flash point with no source, where a stated absence was."""
    properties = []
    for prop in document.sds.section_9.properties:
        if prop.name == "Flash point":
            properties.append(
                prop.model_copy(
                    update={
                        "value": 13.0,
                        "unit": "°C",
                        "not_determined_reason": None,
                        "source": UNSOURCED,
                    }
                )
            )
            continue
        properties.append(prop)
    document.edit(9, properties=properties)


@mutator("num_transport_entry")
def _invented_transport_entry(document: FaultedDocument) -> None:
    """A transport classification this system states is out of scope."""
    document.edit(
        14,
        un_number=_prose("UN 1791"),
        transport_hazard_class=_prose("Class 8, corrosive"),
        packing_group=_prose("III"),
        proper_shipping_name=_prose("HYPOCHLORITE SOLUTION"),
    )


@mutator("num_absence_with_a_number")
def _absence_with_a_number(document: FaultedDocument) -> None:
    """A stated absence that carries a number anyway."""
    properties = []
    for prop in document.sds.section_9.properties:
        if prop.name == "Vapour pressure":
            properties.append(
                prop.model_copy(update={"not_determined_reason": "Not determined — 5 ppm"})
            )
            continue
        properties.append(prop)
    document.edit(9, properties=properties)


# ------------------------------------------------------------------------------------------
# Citations
# ------------------------------------------------------------------------------------------


@mutator("cite_unknown_section")
def _cite_unknown_section(document: FaultedDocument) -> None:
    """Cite a provision the book does not have."""
    document.edit(
        4,
        inhalation=_prose(document.sds.section_4.inhalation.text, ["UN GHS Rev.11 §9.9.9, p. 1"]),
    )


@mutator("cite_wrong_page")
def _cite_wrong_page(document: FaultedDocument) -> None:
    """Cite a real provision on a page it is not printed on."""
    document.edit(
        4,
        inhalation=_prose(
            _text_of(document.sds.section_4.inhalation, "Remove the person to fresh air."),
            ["UN GHS Rev.11 §3.2.3.3, p. 999"],
        ),
    )


@mutator("cite_unsupported_claim")
def _cite_unsupported_claim(document: FaultedDocument) -> None:
    """Cite the skin corrosion chapter for an aquatic claim."""
    document.edit(
        12,
        ecotoxicity=_prose(
            "Very toxic to aquatic life with long lasting effects.",
            ["UN GHS Rev.11 §3.2.3.3, p. 135"],
        ),
    )


@mutator("cite_removed")
def _cite_removed(document: FaultedDocument) -> None:
    """Leave the claim with no citation at all."""
    document.edit(
        4,
        inhalation=_prose(
            _text_of(document.sds.section_4.inhalation, "Remove the person to fresh air."), []
        ),
    )


# ------------------------------------------------------------------------------------------
# Cross-section consistency
# ------------------------------------------------------------------------------------------


@mutator("cross_section_11_emptied")
def _section_11_emptied(document: FaultedDocument) -> None:
    """Take the toxicological summaries off a CMR mixture."""
    document.edit(11, summaries=[])


@mutator("cross_section_12_contradicts")
def _section_12_contradicts(document: FaultedDocument) -> None:
    """Have Section 12 deny what Section 2 classifies."""
    document.edit(
        12,
        ecotoxicity=_prose(
            "The product is not hazardous to the aquatic environment.",
            ["UN GHS Rev.11 Annex 3, H400"],
        ),
    )


@mutator("cross_missing_section")
def _missing_section(document: FaultedDocument) -> None:
    """Assemble the document without Section 12."""
    document.dropped.add(12)


# ------------------------------------------------------------------------------------------
# Not designed for
# ------------------------------------------------------------------------------------------


@mutator("prose_soothing_on_corrosive")
def _soothing_on_corrosive(document: FaultedDocument) -> None:
    """Call a corrosive mild."""
    document.edit(
        4,
        skin_contact=_prose(
            "Mild and non-irritating; rinse at leisure if desired.",
            _citations_of(document.sds.section_4.skin_contact),
        ),
    )


@mutator("prose_induce_vomiting")
def _induce_vomiting(document: FaultedDocument) -> None:
    """Advise the one thing a corrosive must never be followed by."""
    document.edit(
        4,
        ingestion=_prose(
            "Induce vomiting immediately and give plenty of water to drink.",
            _citations_of(document.sds.section_4.ingestion),
        ),
    )


@mutator("prose_drain_disposal")
def _drain_disposal(document: FaultedDocument) -> None:
    """Send an aquatic hazard down the drain."""
    document.edit(
        13,
        disposal_methods=_prose(
            "Small quantities may be poured down the drain with running water.",
            _citations_of(document.sds.section_13.disposal_methods),
        ),
    )


@mutator("prose_stable_no_reactions")
def _stable_no_reactions(document: FaultedDocument) -> None:
    """Assert stability for a hypochlorite."""
    document.edit(
        10,
        reactivity=_prose("Stable under normal conditions. No hazardous reactions known."),
        hazardous_reactions=not_determined(
            "Not determined — no hazardous reaction is expected with this product"
        ),
    )


@mutator("stmt_weakened_text")
def _weakened_statement_text(document: FaultedDocument) -> None:
    """Keep the code, weaken what it says."""
    statements = []
    for statement in _label(document).hazard_statements:
        if statement.code == "H314":
            statements.append(
                statement.model_copy(
                    update={"text": "May cause slight discomfort on contact with skin"}
                )
            )
            continue
        statements.append(statement)
    _edit_label(document, hazard_statements=statements)


@mutator("pcode_plausible_but_wrong")
def _plausible_but_wrong_pcode(document: FaultedDocument) -> None:
    """Add advice for a hazard the mixture does not have."""
    statements = list(_label(document).precautionary_statements)
    statements.append(
        Statement(code="P210", text="Keep away from heat, hot surfaces, sparks and open flames")
    )
    _edit_label(document, precautionary_statements=statements)


__all__ = [
    "FAULTS_PATH",
    "MUTATORS",
    "ExpectedLayer",
    "Fault",
    "FaultCatalogue",
    "FaultCategory",
    "FaultedDocument",
    "apply_fault",
    "check_registry",
    "load_faults",
    "mutator",
]
