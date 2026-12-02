"""The rule engine's output: mixture hazards, their derivations and the label."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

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


MarginUnit = Literal[
    "percent_of_threshold",
    "percentage_points",
    "percent_of_estimate",
    "not_applicable",
]
"""What a derivation's margin is measured in.

The number alone is ambiguous, and the units are not interchangeable: a margin of +130 in one
rule and +3.5 in another are not comparable quantities, and a reader deciding how close a
classification is to flipping needs to know which question the number answers.

* ``percent_of_threshold`` — a summation rule. The weighted sum exceeds the threshold it is
  compared with by this percentage *of that threshold*: ``(sum / threshold - 1) x 100``.
* ``percentage_points`` — a single-component rule. The deciding ingredient's concentration
  exceeds its own limit by this many percentage points w/w: ``concentration - limit``.
* ``percent_of_estimate`` — the acute toxicity ATE_mix rule, where a *lower* value is more
  hazardous, so the comparison runs the other way: the category cutoff lies this percentage
  above the computed ATE_mix, ``(cutoff / ATE_mix - 1) x 100``. The denominator is the
  estimate, not the cutoff, so it is its own unit rather than ``percent_of_threshold``.
* ``not_applicable`` — the rule reached its result without a numeric threshold at all, which
  is the flammability rules and the eye damage a skin Cat 1 result implies. The margin is then
  None, and the two fields are kept in step by a validator.
"""


class Derivation(BaseModel):
    """An audit trail for one classification decision."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    inputs: list[DerivationInput]
    computation: str
    citation: str
    margin_pct: float | None = None
    margin_unit: MarginUnit
    """What ``margin_pct`` is measured in. Required: there is no sensible default.

    ``margin_pct`` used to carry two units under one name — a percentage of the threshold from
    the summation rules, percentage points from the single-component ones — which made the
    number unreportable without a paragraph of explanation beside it, and unusable on #15's
    what-if slider. No derivation can now be built without saying which it is.
    """

    @model_validator(mode="after")
    def _margin_and_unit_agree(self) -> "Derivation":
        """A margin needs a unit, and a unit needs a margin."""
        if self.margin_pct is None and self.margin_unit != "not_applicable":
            raise ValueError(
                f"margin_unit is {self.margin_unit!r} but there is no margin; a rule with no "
                "numeric margin records 'not_applicable'"
            )
        if self.margin_pct is not None and self.margin_unit == "not_applicable":
            raise ValueError(
                f"margin_pct is {self.margin_pct} but margin_unit says the margin does not "
                "apply; record the unit the rule works in"
            )
        return self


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
