"""What a section agent is, and the deterministic stubs standing in for the real ones.

Each agent owns a fixed set of sections and may write only those. The classification is fixed
before any agent runs and no agent may touch it: Sections 1 to 3 carry the rule engine's
result through unchanged, and the agents that own Sections 4 to 16 have no access to the
classification's label elements at all.

The stubs here are not placeholders for the sake of wiring. Sections 1 to 3 are built from the
mixture input, the resolved substance records and the classification, so the graph produces a
real document from real data. Sections 4 to 16 are prose that needs a model to write, so they
state that they are not written yet rather than inventing advice — which is the same rule the
real agents will follow when they have no grounding for a claim.
"""

from typing import Protocol, runtime_checkable

from sds_agent.models import (
    STUB_REASON,
    AccidentalRelease,
    CitedText,
    Composition,
    CompositionEntry,
    Disposal,
    Ecological,
    ExposureControls,
    FireFighting,
    FirstAid,
    HandlingStorage,
    HazardIdentification,
    Identification,
    MixtureClassification,
    MixtureInput,
    OtherInfo,
    PhysicalChemical,
    PropertyValue,
    Regulatory,
    SourceRef,
    StabilityReactivity,
    SubstanceRecord,
    Toxicological,
    Transport,
    VerificationIssue,
    not_determined,
)
from sds_agent.models.sds import SectionValue

TRANSPORT_NOT_CLASSIFIED = (
    "Not determined — transport classification under the UN Model Regulations is outside "
    "this system's scope and must be assigned separately"
)
"""Why Section 14 is empty. This is a scope boundary, not a missing agent."""

SECTION_9_PROPERTIES = (
    "Physical state",
    "Colour",
    "Odour",
    "pH",
    "Melting point/freezing point",
    "Initial boiling point and boiling range",
    "Flash point",
    "Evaporation rate",
    "Flammability",
    "Vapour pressure",
    "Vapour density",
    "Relative density",
    "Solubility",
    "Partition coefficient: n-octanol/water",
    "Auto-ignition temperature",
    "Decomposition temperature",
    "Kinematic viscosity",
)
"""The properties UN GHS Annex 4 Section 9 asks for, in the order it lists them."""


@runtime_checkable
class SectionAgent(Protocol):
    """An agent that writes a fixed group of SDS sections."""

    name: str
    owned_sections: tuple[int, ...]

    def run(
        self, state: "object", feedback: list[VerificationIssue] | None = None
    ) -> dict[int, object]:
        """Write this agent's sections.

        ``feedback`` holds the issues a verification layer raised against this agent's previous
        attempt, so a retry can address them rather than repeat itself. The return value maps
        each owned section number to its section model, and must contain no other section.
        """
        ...


def _stub(section_value_fields: tuple[str, ...]) -> dict[str, SectionValue]:
    """Every named field, each stating that the agent has not been written."""
    return {field: not_determined(STUB_REASON) for field in section_value_fields}


class IdentificationHazardsAgent:
    """Sections 1 to 3, built from the input, the substance records and the classification.

    This agent writes real values. Section 2 carries the classification through untouched;
    Section 3 reports what the data layer resolved for each component, including the H-codes
    each one is classified with and where that came from.
    """

    name: str = "identification_hazards"
    owned_sections: tuple[int, ...] = (1, 2, 3)

    def run(
        self, state: object, feedback: list[VerificationIssue] | None = None
    ) -> dict[int, object]:
        """Build Sections 1 to 3."""
        mixture: MixtureInput = state.input  # type: ignore[attr-defined]
        substances: dict[str, SubstanceRecord] = state.substances  # type: ignore[attr-defined]
        classification: MixtureClassification = state.classification  # type: ignore[attr-defined]
        label_notes: list[str] = list(state.label_notes)  # type: ignore[attr-defined]

        return {
            1: self._identification(mixture),
            2: HazardIdentification(
                classification=classification,
                label_notes=label_notes,
                other_hazards=[],
            ),
            3: self._composition(mixture, substances),
        }

    def _identification(self, mixture: MixtureInput) -> Identification:
        """Section 1. The product is named after what it is made of.

        Supplier and emergency contact details belong to whoever issues the sheet, so they are
        left undetermined rather than invented.
        """
        named = [component.display_name or component.iupac_name for component in mixture.components]
        return Identification(
            product_identifier=CitedText(
                text=f"Mixture of {', '.join(named)}",
                citations=[],
                source_type="user",
            ),
            other_identifiers=[],
            recommended_use=not_determined(STUB_REASON),
            restrictions_on_use=not_determined(STUB_REASON),
            supplier_details=not_determined(
                "Not determined — supplied by the issuer of the safety data sheet"
            ),
            emergency_phone=not_determined(
                "Not determined — supplied by the issuer of the safety data sheet"
            ),
        )

    def _composition(
        self, mixture: MixtureInput, substances: dict[str, SubstanceRecord]
    ) -> Composition:
        """Section 3, one entry per input component, in the order given."""
        entries: list[CompositionEntry] = []
        for component in mixture.components:
            record = substances.get(component.iupac_name.strip().casefold())
            h_codes: list[str] = []
            source: SourceRef | None = None
            if record is not None:
                h_codes = sorted(
                    {
                        classification.h_code
                        for classification in record.classifications
                        if classification.h_code
                    }
                )
                source = next(
                    (
                        classification.source
                        for classification in record.classifications
                        if classification.source is not None
                    ),
                    None,
                )
            entries.append(
                CompositionEntry(
                    display_name=component.display_name or component.iupac_name,
                    iupac_name=component.iupac_name,
                    cas=record.cas if record is not None else None,
                    concentration_pct=component.concentration_pct,
                    h_codes=h_codes,
                    source=source,
                )
            )
        return Composition(components=entries)


class EmergencyResponseAgent:
    """Sections 4 to 6: first aid, fire fighting and accidental release."""

    name: str = "emergency_response"
    owned_sections: tuple[int, ...] = (4, 5, 6)

    def run(
        self, state: object, feedback: list[VerificationIssue] | None = None
    ) -> dict[int, object]:
        """Stubs: emergency advice needs a model to write and provisions to cite."""
        return {
            4: FirstAid(
                **_stub(
                    (
                        "inhalation",
                        "skin_contact",
                        "eye_contact",
                        "ingestion",
                        "symptoms_and_effects",
                        "immediate_medical_attention",
                    )
                )
            ),
            5: FireFighting(
                **_stub(
                    (
                        "suitable_media",
                        "unsuitable_media",
                        "specific_hazards",
                        "protective_equipment",
                    )
                )
            ),
            6: AccidentalRelease(
                **_stub(
                    (
                        "personal_precautions",
                        "environmental_precautions",
                        "containment_and_cleanup",
                    )
                )
            ),
        }


class HandlingExposureAgent:
    """Sections 7 to 10: handling and storage, exposure, properties, stability."""

    name: str = "handling_exposure"
    owned_sections: tuple[int, ...] = (7, 8, 9, 10)

    def run(
        self, state: object, feedback: list[VerificationIssue] | None = None
    ) -> dict[int, object]:
        """Stubs. Section 9 states the absence per property, not once for the section."""
        return {
            7: HandlingStorage(
                **_stub(("safe_handling", "storage_conditions", "incompatibilities"))
            ),
            8: ExposureControls(
                control_parameters=not_determined(STUB_REASON),
                **_stub(
                    (
                        "engineering_controls",
                        "eye_protection",
                        "skin_protection",
                        "respiratory_protection",
                    )
                ),
            ),
            9: PhysicalChemical(
                properties=[
                    PropertyValue(name=name, not_determined_reason=STUB_REASON)
                    for name in SECTION_9_PROPERTIES
                ]
            ),
            10: StabilityReactivity(
                **_stub(
                    (
                        "reactivity",
                        "chemical_stability",
                        "hazardous_reactions",
                        "conditions_to_avoid",
                        "incompatible_materials",
                        "decomposition_products",
                    )
                )
            ),
        }


class ToxEcoRegAgent:
    """Sections 11 to 16: toxicology, ecology, disposal, transport, regulatory, other."""

    name: str = "tox_eco_reg"
    owned_sections: tuple[int, ...] = (11, 12, 13, 14, 15, 16)

    def run(
        self, state: object, feedback: list[VerificationIssue] | None = None
    ) -> dict[int, object]:
        """Stubs. Section 14 states its real reason: transport is out of scope."""
        return {
            11: Toxicological(summaries=[], acute_toxicity_estimates=[]),
            12: Ecological(
                **_stub(
                    (
                        "ecotoxicity",
                        "persistence_degradability",
                        "bioaccumulation",
                        "mobility",
                        "other_effects",
                    )
                )
            ),
            13: Disposal(disposal_methods=not_determined(STUB_REASON)),
            14: Transport(
                un_number=not_determined(TRANSPORT_NOT_CLASSIFIED),
                proper_shipping_name=not_determined(TRANSPORT_NOT_CLASSIFIED),
                transport_hazard_class=not_determined(TRANSPORT_NOT_CLASSIFIED),
                packing_group=not_determined(TRANSPORT_NOT_CLASSIFIED),
                environmental_hazards=not_determined(TRANSPORT_NOT_CLASSIFIED),
            ),
            15: Regulatory(regulations=[]),
            16: OtherInfo(
                revision_date=None,
                data_sources=[],
                abbreviations=[],
                disclaimer="",
            ),
        }


DEFAULT_AGENTS: tuple[SectionAgent, ...] = (
    IdentificationHazardsAgent(),
    EmergencyResponseAgent(),
    HandlingExposureAgent(),
    ToxEcoRegAgent(),
)
"""The four section agents, in the order the graph runs them."""

FANOUT_AGENT_NAMES = ("emergency_response", "handling_exposure", "tox_eco_reg")
"""The three agents that run in parallel once Sections 1 to 3 are written."""
