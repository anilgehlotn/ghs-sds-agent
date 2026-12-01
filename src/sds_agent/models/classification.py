"""The rule engine's output: mixture hazards, their derivations and the label."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from sds_agent.models.common import Confidence, DataGap
from sds_agent.models.hazard import H_CODE_PATTERN, HazardClass

PICTOGRAM_PATTERN = r"^GHS0[1-9]$"
"""GHS pictogram codes ``GHS01`` through ``GHS09``."""

Pictogram = Annotated[str, StringConstraints(pattern=PICTOGRAM_PATTERN)]
"""A GHS pictogram code."""


class DerivationInput(BaseModel):
    """One component's contribution to a rule's evaluation."""

    model_config = ConfigDict(extra="forbid")

    component: str
    category: str | None
    concentration_pct: float | None
    value: float | None = None
    note: str | None = None


class Derivation(BaseModel):
    """An audit trail for one classification decision."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    inputs: list[DerivationInput]
    computation: str
    citation: str
    margin_pct: float | None = None


class MixtureHazard(BaseModel):
    """A hazard class and category assigned to the mixture."""

    model_config = ConfigDict(extra="forbid")

    hazard_class: HazardClass
    category: str
    h_code: str = Field(pattern=H_CODE_PATTERN)
    derivation: Derivation
    confidence: Confidence


class Statement(BaseModel):
    """A coded hazard or precautionary statement."""

    model_config = ConfigDict(extra="forbid")

    code: str
    text: str


class LabelElements(BaseModel):
    """The GHS label for the mixture."""

    model_config = ConfigDict(extra="forbid")

    pictograms: list[Pictogram] = Field(default_factory=list)
    signal_word: Literal["Danger", "Warning"] | None = None
    hazard_statements: list[Statement] = Field(default_factory=list)
    precautionary_statements: list[Statement] = Field(default_factory=list)


class MixtureClassification(BaseModel):
    """The complete classification result for a mixture."""

    model_config = ConfigDict(extra="forbid")

    rule_pack: str
    hazards: list[MixtureHazard] = Field(default_factory=list)
    label: LabelElements
    data_gaps: list[DataGap] = Field(default_factory=list)
