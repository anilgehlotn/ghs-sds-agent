"""Measured data about the mixture itself, as opposed to its components."""

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.models import SourceRef


class MixtureTestData(BaseModel):
    """Measured properties of the mixture as tested.

    Every field is optional. A missing value makes the engine either skip the rule that needs it
    or fall back to an estimate, and record a data gap in both cases.
    """

    model_config = ConfigDict(extra="forbid")

    flash_point_c: float | None = None
    initial_boiling_point_c: float | None = None
    kinematic_viscosity_mm2_s_40c: float | None = Field(default=None, ge=0)
    source: SourceRef
