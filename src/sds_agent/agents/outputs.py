"""What the LLM is allowed to return.

One schema per agent, holding only prose. Nothing here can carry a classification, an H-code
field, a CAS number, an exposure limit or a transport entry — those are set by the rule engine
and the data layer, and the shape of these models is the first line of that guarantee: there is
simply no field for the model to put them in.

Each prose field is a :class:`ProseField`: text plus the ids of the context passages it rests
on. The ids are checked against what the agent actually supplied before any of it reaches a
document.
"""

from pydantic import BaseModel, ConfigDict, Field


class ProseField(BaseModel):
    """One narrative answer and the context it came from."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="The SDS text for this field. No invented numbers.")
    citation_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Ids of the provided context passages this text rests on, exactly as given. "
            "Use a P-statement code such as P305+P351+P338 when the text is that statement."
        ),
    )


class EmergencyResponseOutput(BaseModel):
    """Sections 4 to 6: first aid, fire fighting, accidental release."""

    model_config = ConfigDict(extra="forbid")

    inhalation: ProseField
    skin_contact: ProseField
    eye_contact: ProseField
    ingestion: ProseField
    symptoms_and_effects: ProseField
    immediate_medical_attention: ProseField
    suitable_media: ProseField
    unsuitable_media: ProseField
    specific_hazards: ProseField
    protective_equipment: ProseField
    personal_precautions: ProseField
    environmental_precautions: ProseField
    containment_and_cleanup: ProseField


class HandlingExposureOutput(BaseModel):
    """Sections 7, 8 and 10. Section 9 is not here: its values are never written by an LLM."""

    model_config = ConfigDict(extra="forbid")

    safe_handling: ProseField
    storage_conditions: ProseField
    incompatibilities: ProseField
    engineering_controls: ProseField
    eye_protection: ProseField
    skin_protection: ProseField
    respiratory_protection: ProseField
    reactivity: ProseField
    chemical_stability: ProseField
    hazardous_reactions: ProseField
    conditions_to_avoid: ProseField
    incompatible_materials: ProseField
    decomposition_products: ProseField


class ToxEcoRegOutput(BaseModel):
    """Sections 11 to 13. Sections 14 to 16 carry no LLM prose at all."""

    model_config = ConfigDict(extra="forbid")

    toxicological_summaries: list[ProseField] = Field(
        default_factory=list,
        description="One entry per health effect the context supports. May be empty.",
    )
    ecotoxicity: ProseField
    persistence_degradability: ProseField
    bioaccumulation: ProseField
    mobility: ProseField
    other_effects: ProseField
    disposal_methods: ProseField


OUTPUT_SCHEMAS = {
    "emergency_response": EmergencyResponseOutput,
    "handling_exposure": HandlingExposureOutput,
    "tox_eco_reg": ToxEcoRegOutput,
}
"""The schema each agent asks for, by agent name."""
