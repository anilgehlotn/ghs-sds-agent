"""Shared primitives: provenance, data gaps and confidence levels."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

SourceType = Literal[
    "pubchem",
    "clp_annex_vi",
    "curated",
    "rule_engine",
    "estimate",
    "llm",
    "user",
]
"""Where a value came from."""

Confidence = Literal["high", "medium", "low"]
"""How much trust to place in a derived result."""


class SourceRef(BaseModel):
    """Provenance for a single value."""

    model_config = ConfigDict(extra="forbid")

    source_type: SourceType
    reference: str
    url: str | None = None


class DataGap(BaseModel):
    """A missing input that limits or blocks a classification."""

    model_config = ConfigDict(extra="forbid")

    field: str
    component: str | None = None
    impact: str
    recommendation: str
