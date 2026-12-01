"""The sixteen SDS sections, and the document that holds them.

Field names follow the headings of UN GHS Annex 4, so a reviewer can read a section of the
output beside the corresponding section of the standard.

Two shapes carry every narrative value:

* :class:`CitedText` — text that something stands behind, naming the provisions it rests on
  and where the text came from.
* :class:`NotDetermined` — a value this system does not have, with the reason. A wrong number
  in an SDS is worse than an acknowledged gap, so nothing is filled in by guessing.

A field typed ``CitedText | NotDetermined`` therefore always says which of the two it is;
there is no third state where a value exists but has nothing behind it.
"""

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sds_agent.models.classification import MixtureClassification
from sds_agent.models.common import SourceRef, SourceType

NOT_DETERMINED_TEXT = "Not determined — data/test required"
"""The wording an SDS uses for a value that has not been established."""

STUB_REASON = "stub: agent not implemented"
"""Placeholder reason used while the section agents are deterministic stubs."""


class CitedText(BaseModel):
    """A piece of SDS prose, with the provisions it rests on."""

    model_config = ConfigDict(extra="forbid")

    text: str
    citations: list[str] = Field(default_factory=list)
    """Formatted citations, e.g. ``UN GHS Rev.11 §A4.3.4, p. 452``."""

    source_type: SourceType = "rule_engine"


class NotDetermined(BaseModel):
    """A value this system does not have, and why."""

    model_config = ConfigDict(extra="forbid")

    reason: str = NOT_DETERMINED_TEXT


SectionValue = CitedText | NotDetermined
"""Either a value with something behind it, or a stated absence."""


def not_determined(reason: str = NOT_DETERMINED_TEXT) -> NotDetermined:
    """A stated absence, so a stub agent reads the same way everywhere."""
    return NotDetermined(reason=reason)


class CompositionEntry(BaseModel):
    """One component as Section 3 reports it."""

    model_config = ConfigDict(extra="forbid")

    display_name: str
    iupac_name: str
    cas: str | None = None
    concentration_pct: float | None = None
    h_codes: list[str] = Field(default_factory=list)
    source: SourceRef | None = None


class ExposureLimit(BaseModel):
    """One occupational exposure limit, as Section 8 reports it."""

    model_config = ConfigDict(extra="forbid")

    component: str
    limit_type: str
    """What kind of limit this is, e.g. ``TWA`` or ``STEL``."""

    value: float | None = None
    unit: str | None = None
    basis: str | None = None
    """The authority or list the limit comes from, as published."""

    source: SourceRef | None = None


class PropertyValue(BaseModel):
    """One physical or chemical property, measured or explicitly absent.

    Section 9 is where invented numbers would do the most damage, so a property either carries
    a value with a source or says why it has none.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float | None = None
    unit: str | None = None
    text: str | None = None
    source: SourceRef | None = None
    not_determined_reason: str | None = None

    @model_validator(mode="after")
    def _check_value_or_reason(self) -> "PropertyValue":
        """Require either a sourced value or a reason for its absence, never both."""
        has_value = self.value is not None or self.text is not None
        if has_value and self.not_determined_reason is not None:
            raise ValueError(
                f"property {self.name!r} has both a value and a not_determined_reason; "
                "it must have exactly one"
            )
        if has_value and self.source is None:
            raise ValueError(f"property {self.name!r} has a value but no source")
        if not has_value and self.not_determined_reason is None:
            raise ValueError(
                f"property {self.name!r} has no value and no not_determined_reason; "
                "an empty property must say why"
            )
        return self


# ------------------------------------------------------------------------------------------
# The sixteen sections
# ------------------------------------------------------------------------------------------


class Identification(BaseModel):
    """Section 1: Identification."""

    model_config = ConfigDict(extra="forbid")

    product_identifier: SectionValue = Field(default_factory=not_determined)
    other_identifiers: list[CitedText] = Field(default_factory=list)
    recommended_use: SectionValue = Field(default_factory=not_determined)
    restrictions_on_use: SectionValue = Field(default_factory=not_determined)
    supplier_details: SectionValue = Field(default_factory=not_determined)
    emergency_phone: SectionValue = Field(default_factory=not_determined)


class HazardIdentification(BaseModel):
    """Section 2: Hazard identification.

    The classification is the rule engine's result, carried through unchanged. No agent may
    add, drop or alter a hazard, an H-code, a pictogram or the signal word.
    """

    model_config = ConfigDict(extra="forbid")

    classification: MixtureClassification
    label_notes: list[str] = Field(default_factory=list)
    other_hazards: list[CitedText] = Field(default_factory=list)


class Composition(BaseModel):
    """Section 3: Composition / information on ingredients."""

    model_config = ConfigDict(extra="forbid")

    components: list[CompositionEntry] = Field(default_factory=list)


class FirstAid(BaseModel):
    """Section 4: First-aid measures."""

    model_config = ConfigDict(extra="forbid")

    inhalation: SectionValue = Field(default_factory=not_determined)
    skin_contact: SectionValue = Field(default_factory=not_determined)
    eye_contact: SectionValue = Field(default_factory=not_determined)
    ingestion: SectionValue = Field(default_factory=not_determined)
    symptoms_and_effects: SectionValue = Field(default_factory=not_determined)
    immediate_medical_attention: SectionValue = Field(default_factory=not_determined)


class FireFighting(BaseModel):
    """Section 5: Fire-fighting measures."""

    model_config = ConfigDict(extra="forbid")

    suitable_media: SectionValue = Field(default_factory=not_determined)
    unsuitable_media: SectionValue = Field(default_factory=not_determined)
    specific_hazards: SectionValue = Field(default_factory=not_determined)
    protective_equipment: SectionValue = Field(default_factory=not_determined)


class AccidentalRelease(BaseModel):
    """Section 6: Accidental release measures."""

    model_config = ConfigDict(extra="forbid")

    personal_precautions: SectionValue = Field(default_factory=not_determined)
    environmental_precautions: SectionValue = Field(default_factory=not_determined)
    containment_and_cleanup: SectionValue = Field(default_factory=not_determined)


class HandlingStorage(BaseModel):
    """Section 7: Handling and storage."""

    model_config = ConfigDict(extra="forbid")

    safe_handling: SectionValue = Field(default_factory=not_determined)
    storage_conditions: SectionValue = Field(default_factory=not_determined)
    incompatibilities: SectionValue = Field(default_factory=not_determined)


class ExposureControls(BaseModel):
    """Section 8: Exposure controls / personal protection."""

    model_config = ConfigDict(extra="forbid")

    control_parameters: list[ExposureLimit] | NotDetermined = Field(default_factory=not_determined)
    engineering_controls: SectionValue = Field(default_factory=not_determined)
    eye_protection: SectionValue = Field(default_factory=not_determined)
    skin_protection: SectionValue = Field(default_factory=not_determined)
    respiratory_protection: SectionValue = Field(default_factory=not_determined)


class PhysicalChemical(BaseModel):
    """Section 9: Physical and chemical properties."""

    model_config = ConfigDict(extra="forbid")

    properties: list[PropertyValue] = Field(default_factory=list)


class StabilityReactivity(BaseModel):
    """Section 10: Stability and reactivity."""

    model_config = ConfigDict(extra="forbid")

    reactivity: SectionValue = Field(default_factory=not_determined)
    chemical_stability: SectionValue = Field(default_factory=not_determined)
    hazardous_reactions: SectionValue = Field(default_factory=not_determined)
    conditions_to_avoid: SectionValue = Field(default_factory=not_determined)
    incompatible_materials: SectionValue = Field(default_factory=not_determined)
    decomposition_products: SectionValue = Field(default_factory=not_determined)


class Toxicological(BaseModel):
    """Section 11: Toxicological information."""

    model_config = ConfigDict(extra="forbid")

    summaries: list[CitedText] = Field(default_factory=list)
    acute_toxicity_estimates: list[str] = Field(default_factory=list)


class Ecological(BaseModel):
    """Section 12: Ecological information."""

    model_config = ConfigDict(extra="forbid")

    ecotoxicity: SectionValue = Field(default_factory=not_determined)
    persistence_degradability: SectionValue = Field(default_factory=not_determined)
    bioaccumulation: SectionValue = Field(default_factory=not_determined)
    mobility: SectionValue = Field(default_factory=not_determined)
    other_effects: SectionValue = Field(default_factory=not_determined)


class Disposal(BaseModel):
    """Section 13: Disposal considerations."""

    model_config = ConfigDict(extra="forbid")

    disposal_methods: SectionValue = Field(default_factory=not_determined)


class Transport(BaseModel):
    """Section 14: Transport information.

    Transport classification is a separate regulatory exercise from GHS supply classification
    and this system does not perform it, so every field stays undetermined by design.
    """

    model_config = ConfigDict(extra="forbid")

    un_number: SectionValue = Field(default_factory=not_determined)
    proper_shipping_name: SectionValue = Field(default_factory=not_determined)
    transport_hazard_class: SectionValue = Field(default_factory=not_determined)
    packing_group: SectionValue = Field(default_factory=not_determined)
    environmental_hazards: SectionValue = Field(default_factory=not_determined)


class Regulatory(BaseModel):
    """Section 15: Regulatory information."""

    model_config = ConfigDict(extra="forbid")

    regulations: list[CitedText] = Field(default_factory=list)


class OtherInfo(BaseModel):
    """Section 16: Other information."""

    model_config = ConfigDict(extra="forbid")

    revision_date: dt.date | None = None
    data_sources: list[str] = Field(default_factory=list)
    abbreviations: list[str] = Field(default_factory=list)
    disclaimer: str = ""


# ------------------------------------------------------------------------------------------
# The document
# ------------------------------------------------------------------------------------------

SectionStatus = Literal["ok", "needs_review"]
"""Whether a section can be trusted as written, or needs a human to look at it."""

VerificationLayer = Literal["L0", "L1", "L2", "L3", "L4", "L5"]
"""Which verification layer raised an issue; see docs/ARCHITECTURE.md."""


class VerificationIssue(BaseModel):
    """One problem a verification layer found."""

    model_config = ConfigDict(extra="forbid")

    layer: VerificationLayer
    section: int | None = None
    field: str | None = None
    rule_id: str
    message: str
    severity: Literal["error", "warning"] = "error"


class ComplianceReport(BaseModel):
    """The supervisor's verdict on the finished document."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    issues: list[VerificationIssue] = Field(default_factory=list)
    summary: str = ""


class RunManifest(BaseModel):
    """What produced one document, so a run can be reproduced and audited."""

    model_config = ConfigDict(extra="forbid")

    input_sha256: str
    substance_snapshot_id: str
    rule_pack: str
    models: dict[str, str] = Field(default_factory=dict)
    """Which model wrote each section group. ``stub`` while the agents are deterministic."""

    prompt_versions: dict[str, str] = Field(default_factory=dict)
    created_at: dt.datetime


class SafetyDataSheet(BaseModel):
    """A complete 16-section safety data sheet."""

    model_config = ConfigDict(extra="forbid")

    section_1: Identification
    section_2: HazardIdentification
    section_3: Composition
    section_4: FirstAid
    section_5: FireFighting
    section_6: AccidentalRelease
    section_7: HandlingStorage
    section_8: ExposureControls
    section_9: PhysicalChemical
    section_10: StabilityReactivity
    section_11: Toxicological
    section_12: Ecological
    section_13: Disposal
    section_14: Transport
    section_15: Regulatory
    section_16: OtherInfo
    section_status: dict[int, SectionStatus] = Field(default_factory=dict)
    compliance: ComplianceReport
    manifest: RunManifest

    def section(self, number: int) -> BaseModel:
        """One section by its number, so callers need not build the attribute name."""
        try:
            return getattr(self, f"section_{number}")  # type: ignore[no-any-return]
        except AttributeError:
            raise KeyError(f"no SDS section numbered {number}") from None


SECTION_MODELS: dict[int, type[BaseModel]] = {
    1: Identification,
    2: HazardIdentification,
    3: Composition,
    4: FirstAid,
    5: FireFighting,
    6: AccidentalRelease,
    7: HandlingStorage,
    8: ExposureControls,
    9: PhysicalChemical,
    10: StabilityReactivity,
    11: Toxicological,
    12: Ecological,
    13: Disposal,
    14: Transport,
    15: Regulatory,
    16: OtherInfo,
}
"""The model that belongs to each section number, for assembly and validation."""
