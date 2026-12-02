"""Why each H-code mismatch happened, read from a committed file and never guessed.

A single recall number says nothing a reader can act on: six missing codes that no harmonised
data could have produced mean something entirely different from six the engine got wrong. So
every mismatch is categorised — and the categorisation is **data, not code**. It lives in
``eval/mismatch_categories.yaml``, one entry per mixture, H-code and direction, each with a
reason and the evidence behind it.

The runner looks entries up and reports what it finds:

* a mismatch with no entry is **uncategorised**, and says so in the report rather than being
  quietly dropped into a bucket;
* an entry that matches no current mismatch is **stale** — the engine, the data or the ground
  truth moved, and the explanation no longer describes anything;
* an entry with ``reviewed: false`` is a draft nobody has checked, and the report says how
  many of those the headline rests on.

Nothing here can change a result. The categories explain the comparison; they cannot alter
what matched.
"""

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sds_agent.models import H_CODE_PATTERN

CATEGORIES_PATH = Path("eval/mismatch_categories.yaml")
"""Where the committed categorisation lives."""

MismatchCategory = Literal[
    "engine_error",
    "data_gap",
    "method_difference",
    "supplier_self_classification",
    "jurisdiction_difference",
]
"""The five things a mismatch can be. Every entry picks exactly one.

* ``engine_error`` — the data this system holds, under the rules it implements, should have
  produced the code (or should not have produced an extra one). The engine is wrong.
* ``data_gap`` — the datum that would settle it is absent, and the absence is the reason: a
  measurement only a test on the mixture can supply, or a value no source we have carries.
* ``method_difference`` — both classify the hazard, by different routes: the supplier measured
  the mixture, this system estimated it from the components, and the two disagree.
* ``supplier_self_classification`` — the harmonised data holds no basis for the code; the
  supplier classified from its own data, as it may and often must.
* ``jurisdiction_difference`` — the code follows from EU CLP where UN GHS does not ask for it,
  or the reverse. Reserved for a real difference between the two texts, not for a supplier's
  choice within either.
"""

Direction = Literal["missing", "extra"]
"""``missing`` is in the ground truth and not in ours; ``extra`` is the other way round."""


class MismatchEntry(BaseModel):
    """One explained mismatch."""

    model_config = ConfigDict(extra="forbid")

    mixture: str
    h_code: str = Field(pattern=H_CODE_PATTERN)
    direction: Direction
    category: MismatchCategory
    reason: str
    """One line, in the terms of the rule or the data. Not a restatement of the category."""

    evidence: list[str] = Field(min_length=1)
    """What a reviewer can check: the Annex VI row, the ground-truth SDS line, the rule and its
    arithmetic. An entry with no evidence is an opinion, so the model refuses one."""

    reviewed: bool = False
    """Whether a human has checked this entry. Drafts are counted in the report, not hidden."""

    reviewed_by: str | None = None
    reviewed_on: date | None = None
    """Who checked it and when. Required once ``reviewed`` is true.

    An entry that claims review without saying whose is worth no more than a draft: the
    categories decide how the headline table reads, and a reader of that table should be able
    to ask the person who signed off on it.
    """

    @field_validator("reason")
    @classmethod
    def _reason_says_something(cls, value: str) -> str:
        """A reason has to be a sentence, not a shrug."""
        if len(value.strip()) < 20:
            raise ValueError("a reason must say why, in a sentence")
        return value.strip()

    @model_validator(mode="after")
    def _review_is_attributed(self) -> "MismatchEntry":
        """A reviewed entry says who reviewed it and when."""
        if self.reviewed and not (self.reviewed_by and self.reviewed_on):
            raise ValueError(
                "reviewed: true needs reviewed_by and reviewed_on; an unattributed sign-off "
                "is worth no more than a draft"
            )
        return self

    @property
    def key(self) -> tuple[str, str, str]:
        """How the runner finds this entry."""
        return (self.mixture, self.h_code, self.direction)


class MismatchCatalog(BaseModel):
    """Every explained mismatch, keyed for lookup."""

    model_config = ConfigDict(extra="forbid")

    entries: list[MismatchEntry] = Field(default_factory=list)

    @field_validator("entries")
    @classmethod
    def _no_duplicate_keys(cls, value: list[MismatchEntry]) -> list[MismatchEntry]:
        """One explanation per mismatch; two would mean the file disagrees with itself."""
        seen: set[tuple[str, str, str]] = set()
        for entry in value:
            if entry.key in seen:
                raise ValueError(f"duplicate entry for {entry.key}")
            seen.add(entry.key)
        return value

    @property
    def by_key(self) -> dict[tuple[str, str, str], MismatchEntry]:
        """The entries, keyed by mixture, H-code and direction."""
        return {entry.key: entry for entry in self.entries}

    def find(self, mixture: str, h_code: str, direction: str) -> MismatchEntry | None:
        """The entry explaining one mismatch, or None when nothing explains it."""
        return self.by_key.get((mixture, h_code, direction))


def load_categories(path: Path | str = CATEGORIES_PATH) -> MismatchCatalog:
    """Load the committed categorisation.

    A missing file is an empty catalog rather than an error: the runner then reports every
    mismatch as uncategorised, which is the truth about a repository that has not written the
    file yet.
    """
    file_path = Path(path)
    if not file_path.is_file():
        return MismatchCatalog()
    payload = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
    return MismatchCatalog.model_validate(payload)
