"""Per-substance hazard data: classifications, limits, M-factors and ATEs."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sds_agent.models.common import SourceRef

H_CODE_PATTERN = r"^(EU)?H\d{3}[A-Za-z]{0,3}$"
"""Hazard statement codes such as ``H314``, ``H360FD`` or ``EUH071``."""


class HazardClass(StrEnum):
    """UN GHS hazard classes used by this system."""

    ACUTE_TOXICITY_ORAL = "acute_toxicity_oral"
    ACUTE_TOXICITY_DERMAL = "acute_toxicity_dermal"
    ACUTE_TOXICITY_INHALATION = "acute_toxicity_inhalation"
    SKIN_CORROSION_IRRITATION = "skin_corrosion_irritation"
    SERIOUS_EYE_DAMAGE_IRRITATION = "serious_eye_damage_irritation"
    RESPIRATORY_SENSITISATION = "respiratory_sensitisation"
    SKIN_SENSITISATION = "skin_sensitisation"
    GERM_CELL_MUTAGENICITY = "germ_cell_mutagenicity"
    CARCINOGENICITY = "carcinogenicity"
    REPRODUCTIVE_TOXICITY = "reproductive_toxicity"
    STOT_SINGLE_EXPOSURE = "stot_single_exposure"
    STOT_REPEATED_EXPOSURE = "stot_repeated_exposure"
    ASPIRATION_HAZARD = "aspiration_hazard"
    AQUATIC_ACUTE = "aquatic_acute"
    AQUATIC_CHRONIC = "aquatic_chronic"
    FLAMMABLE_LIQUID = "flammable_liquid"
    OXIDISING_LIQUID = "oxidising_liquid"
    CORROSIVE_TO_METALS = "corrosive_to_metals"


AQUATIC_HAZARD_CLASSES = frozenset({HazardClass.AQUATIC_ACUTE, HazardClass.AQUATIC_CHRONIC})
"""Hazard classes that an M-factor may be attached to."""

ExposureRoute = Literal[
    "oral",
    "dermal",
    "inhalation_gas",
    "inhalation_vapour",
    "inhalation_dust_mist",
]
"""Route of exposure for an acute toxicity estimate."""


class HazardClassification(BaseModel):
    """A single harmonised or sourced classification for a substance."""

    model_config = ConfigDict(extra="forbid")

    hazard_class: HazardClass
    category: str
    h_code: str = Field(pattern=H_CODE_PATTERN)
    source: SourceRef


class SpecificConcentrationLimit(BaseModel):
    """A substance-specific concentration limit (SCL) band."""

    model_config = ConfigDict(extra="forbid")

    hazard_class: HazardClass
    category: str
    lower_pct: float = Field(ge=0, le=100)
    upper_pct: float | None = None
    source: SourceRef

    @model_validator(mode="after")
    def _check_band(self) -> "SpecificConcentrationLimit":
        """Require the upper bound, when given, to sit above the lower bound."""
        if self.upper_pct is not None and self.upper_pct <= self.lower_pct:
            raise ValueError("upper_pct must be greater than lower_pct")
        return self


class MFactor(BaseModel):
    """An aquatic M-factor multiplying a component's contribution."""

    model_config = ConfigDict(extra="forbid")

    hazard_class: HazardClass
    value: int = Field(ge=1)
    source: SourceRef

    @field_validator("hazard_class")
    @classmethod
    def _check_aquatic(cls, v: HazardClass) -> HazardClass:
        """Reject hazard classes that cannot carry an M-factor."""
        if v not in AQUATIC_HAZARD_CLASSES:
            raise ValueError("hazard_class must be aquatic_acute or aquatic_chronic")
        return v


class AcuteToxicityEstimate(BaseModel):
    """An ATE for one exposure route."""

    model_config = ConfigDict(extra="forbid")

    route: ExposureRoute
    value: float = Field(gt=0)
    unit: str
    is_converted_from_category: bool = False
    source: SourceRef
