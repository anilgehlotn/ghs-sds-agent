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
    CitedText,
    Composition,
    CompositionEntry,
    HazardIdentification,
    Identification,
    MixtureClassification,
    MixtureInput,
    SourceRef,
    SubstanceRecord,
    VerificationIssue,
    not_determined,
)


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
            recommended_use=not_determined(SUPPLIED_BY_ISSUER),
            restrictions_on_use=not_determined(SUPPLIED_BY_ISSUER),
            supplier_details=not_determined(SUPPLIED_BY_ISSUER),
            emergency_phone=not_determined(SUPPLIED_BY_ISSUER),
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


SUPPLIED_BY_ISSUER = "Not determined — supplied by the issuer of the safety data sheet"
"""Why parts of Section 1 are blank.

The product's intended use, its restrictions, the supplier and the emergency number all belong
to whoever places the mixture on the market. They are not missing data; they are the issuer's
to fill in, and inventing them would put a fictitious company on a compliance document.
"""


DEFAULT_AGENT_NAMES = (
    "identification_hazards",
    "emergency_response",
    "handling_exposure",
    "tox_eco_reg",
)
"""Every agent, in the order the graph runs them. The last three run in parallel."""

FANOUT_AGENT_NAMES = ("emergency_response", "handling_exposure", "tox_eco_reg")
"""The three agents that run in parallel once Sections 1 to 3 are written."""


def default_agents(
    client: object | None = None, grounding: object | None = None
) -> tuple[SectionAgent, ...]:
    """The four section agents.

    ``client`` is None in template mode, which needs no key and makes no network call; the
    three prose agents then build their text from the statements the rule engine selected.
    """
    from sds_agent.agents.grounding import Grounding
    from sds_agent.agents.sections import (
        EmergencyResponseAgent,
        HandlingExposureAgent,
        ToxEcoRegAgent,
    )

    shared = grounding if grounding is not None else Grounding()
    return (
        IdentificationHazardsAgent(),
        EmergencyResponseAgent(client=client, grounding=shared),  # type: ignore[arg-type]
        HandlingExposureAgent(client=client, grounding=shared),  # type: ignore[arg-type]
        ToxEcoRegAgent(client=client, grounding=shared),  # type: ignore[arg-type]
    )
