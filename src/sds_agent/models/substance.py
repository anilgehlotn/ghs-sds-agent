"""Mixture input and resolved per-substance records."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from sds_agent.models.common import DataGap, SourceRef
from sds_agent.models.hazard import (
    AcuteToxicityEstimate,
    HazardClassification,
    MFactor,
    SpecificConcentrationLimit,
)

CONCENTRATION_SUM_TOLERANCE_PCT = 0.01
"""Slack allowed when checking that concentrations sum to at most 100%."""

NonEmptyName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
"""A stripped, non-empty name."""


class Component(BaseModel):
    """One component of a mixture as supplied by the caller."""

    model_config = ConfigDict(extra="forbid")

    iupac_name: NonEmptyName
    concentration_pct: float | None = Field(default=None, gt=0, le=100)
    display_name: str | None = None


class MixtureInput(BaseModel):
    """The mixture to classify."""

    model_config = ConfigDict(extra="forbid")

    components: list[Component] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_concentration_sum(self) -> "MixtureInput":
        """Require known concentrations to sum to at most 100%."""
        total = sum(c.concentration_pct for c in self.components if c.concentration_pct is not None)
        if total > 100.0 + CONCENTRATION_SUM_TOLERANCE_PCT:
            raise ValueError(f"concentrations sum to {total}%, which exceeds 100%")
        return self

    @model_validator(mode="after")
    def _check_unique_names(self) -> "MixtureInput":
        """Reject the same IUPAC name appearing twice, ignoring case."""
        seen: set[str] = set()
        for component in self.components:
            key = component.iupac_name.casefold()
            if key in seen:
                raise ValueError(f"duplicate component iupac_name: {component.iupac_name!r}")
            seen.add(key)
        return self


class MeasuredValue(BaseModel):
    """A measured physical quantity with its unit and provenance."""

    model_config = ConfigDict(extra="forbid")

    value: float
    unit: str
    source: SourceRef


class PhysicalProperties(BaseModel):
    """Physical and chemical properties relevant to classification."""

    model_config = ConfigDict(extra="forbid")

    physical_state: str | None = None
    flash_point_c: MeasuredValue | None = None
    initial_boiling_point_c: MeasuredValue | None = None
    ph: MeasuredValue | None = None


class SubstanceRecord(BaseModel):
    """Everything the data layer resolved for one input name."""

    model_config = ConfigDict(extra="forbid")

    input_name: str
    resolved: bool
    cid: int | None = None
    cas: str | None = None
    inchikey: str | None = None
    smiles: str | None = None
    molecular_formula: str | None = None
    preferred_name: str | None = None
    classifications: list[HazardClassification] = Field(default_factory=list)
    specific_concentration_limits: list[SpecificConcentrationLimit] = Field(default_factory=list)
    m_factors: list[MFactor] = Field(default_factory=list)
    acute_toxicity_estimates: list[AcuteToxicityEstimate] = Field(default_factory=list)
    properties: PhysicalProperties = Field(default_factory=PhysicalProperties)
    data_gaps: list[DataGap] = Field(default_factory=list)
