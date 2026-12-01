"""Ground-truth records for the evaluation mixtures, and loaders for the YAML files."""

from datetime import date, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sds_agent.models import (
    H_CODE_PATTERN,
    HazardClass,
    MixtureInput,
    Pictogram,
)

NOT_CLASSIFIED_NOTE = "not classified"
"""Phrase a note must contain to justify a frozen record with no expected hazards."""


class GroundTruthSource(BaseModel):
    """One supplier SDS used as a ground-truth source."""

    model_config = ConfigDict(extra="forbid")

    supplier: str
    product_number: str | None = None
    sds_revision_date: date | None = None
    jurisdiction: str
    url: str | None = None
    local_file: str | None = None


class CompositionEntry(BaseModel):
    """One component as the source SDS Section 3 declares it."""

    model_config = ConfigDict(extra="forbid")

    name: str
    cas: str | None = None
    concentration_pct_or_range: str | None = None


class GroundTruthHazard(BaseModel):
    """One expected hazard, copied from SDS Section 2.1."""

    model_config = ConfigDict(extra="forbid")

    hazard_class: HazardClass
    category: str
    h_code: str = Field(pattern=H_CODE_PATTERN)


class ExpectedClassification(BaseModel):
    """The classification and label the source SDS states."""

    model_config = ConfigDict(extra="forbid")

    hazards: list[GroundTruthHazard] = Field(default_factory=list)
    pictograms: list[Pictogram] = Field(default_factory=list)
    signal_word: Literal["Danger", "Warning"] | None = None
    p_statements: list[str] = Field(default_factory=list)


class GroundTruth(BaseModel):
    """The frozen expected result for one evaluation mixture."""

    model_config = ConfigDict(extra="forbid")

    id: str
    product_name: str = ""
    frozen: bool = False
    frozen_at: datetime | None = None
    sources: list[GroundTruthSource] = Field(default_factory=list)
    composition_from_sds: list[CompositionEntry] = Field(default_factory=list)
    expected: ExpectedClassification = Field(default_factory=ExpectedClassification)
    source_disagreements: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _check_frozen_is_complete(self) -> "GroundTruth":
        """Require a frozen record to be fully sourced and dated."""
        if not self.frozen:
            return self
        if not self.sources:
            raise ValueError("a frozen ground truth needs at least one source")
        if self.frozen_at is None:
            raise ValueError("a frozen ground truth needs frozen_at")
        if not self.expected.hazards and NOT_CLASSIFIED_NOTE not in self.notes.casefold():
            raise ValueError(
                "a frozen ground truth needs expected.hazards, "
                f"or a note explaining {NOT_CLASSIFIED_NOTE!r}"
            )
        return self


def _read_yaml(path: Path | str) -> dict[str, object]:
    """Load a YAML mapping from disk."""
    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def load_mixture(path: Path | str) -> MixtureInput:
    """Load an evaluation mixture file as a MixtureInput."""
    data = _read_yaml(path)
    return MixtureInput.model_validate({"components": data.get("components")})


def load_ground_truth(path: Path | str) -> GroundTruth:
    """Load a ground-truth file."""
    return GroundTruth.model_validate(_read_yaml(path))
