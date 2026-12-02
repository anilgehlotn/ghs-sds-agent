"""Fixtures for the verification tests.

Every test starts from a sheet the template-mode graph really produced, then tampers with one
field. That is the shape #18 needs — faults injected into a finished document — and it means a
test can only pass by catching a fault in output the system actually emits.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

from sds_agent.graph import run_sds
from sds_agent.graph.nodes import snapshot_provider
from sds_agent.models import (
    CitedText,
    Component,
    MixtureInput,
    NotDetermined,
    SafetyDataSheet,
)
from sds_agent.rule_engine import build_mixture_classification, classify_hazards

MIXTURE_DIR = Path("eval/mixtures")


def mixture_files() -> list[Path]:
    """Every evaluation mixture, in a stable order."""
    return sorted(MIXTURE_DIR.glob("*.yaml"))


def load_mixture(name: str) -> MixtureInput:
    """One evaluation mixture by file stem."""
    payload = yaml.safe_load((MIXTURE_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return MixtureInput(components=[Component(**c) for c in payload["components"]])


def classification_for(mixture: MixtureInput) -> Any:
    """The rule engine's result for one mixture, as the graph would compute it."""
    classification, _notes = build_mixture_classification(
        classify_hazards(mixture.components, snapshot_provider()(mixture))
    )
    return classification


class Case:
    """One mixture, its sheet and its classification, ready to be tampered with."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.mixture = load_mixture(name)
        self.classification = classification_for(self.mixture)
        self.sds = run_sds(self.mixture)

    def tampered(self, section: int, field: str, value: Any) -> SafetyDataSheet:
        """A copy of the sheet with one field replaced.

        Built by round-tripping through a dict so the result is a genuinely separate document
        and the original stays untouched for the pass half of each test.
        """
        payload = self.sds.model_dump()
        payload[f"section_{section}"][field] = value
        return SafetyDataSheet.model_validate(payload)

    def blanked(self, section: int, field: str, reason: str = "removed by a test") -> Any:
        """The sheet with one field turned into a stated absence."""
        return self.tampered(section, field, NotDetermined(reason=reason).model_dump())

    def with_text(self, section: int, field: str, text: str, *citations: str) -> Any:
        """The sheet with one field replaced by given prose."""
        return self.tampered(
            section,
            field,
            CitedText(text=text, citations=list(citations), source_type="llm").model_dump(),
        )


# The mixtures chosen so that each L2 trigger has a real sheet to be checked against.
CASES = {
    "flammable": "m1_ethanol_70",
    "inhalation": "m2_xylenes",
    "irritant": "m3_hydrochloric_acid_10",
    "corrosive_aquatic": "m4_sodium_hypochlorite_5",
    "cmr": "m5_formalin_37",
    "eye_damage": "m6_hydrogen_peroxide_30",
}
"""Which evaluation mixture exercises which hazard group, from their real classifications."""


@pytest.fixture(scope="module")
def flammable() -> Case:
    """Ethanol 70%: H225, so the flammable rules apply."""
    return Case(CASES["flammable"])


@pytest.fixture(scope="module")
def inhalation() -> Case:
    """Xylenes: H332 among others, so the inhalation rules apply."""
    return Case(CASES["inhalation"])


@pytest.fixture(scope="module")
def irritant() -> Case:
    """Hydrochloric acid 10%: H315/H319/H335, no corrosion and no aquatic hazard."""
    return Case(CASES["irritant"])


@pytest.fixture(scope="module")
def corrosive_aquatic() -> Case:
    """Sodium hypochlorite 5%: H314 and H400/H411."""
    return Case(CASES["corrosive_aquatic"])


@pytest.fixture(scope="module")
def cmr() -> Case:
    """Formalin 37%: H341 and H350, plus acute toxicity."""
    return Case(CASES["cmr"])


@pytest.fixture(scope="module")
def eye_damage() -> Case:
    """Hydrogen peroxide 30%: H318 without H314."""
    return Case(CASES["eye_damage"])
