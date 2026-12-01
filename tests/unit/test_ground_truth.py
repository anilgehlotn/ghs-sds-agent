"""Tests for the evaluation mixture inputs and ground-truth templates."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from sds_agent.evaluation import GroundTruth, load_ground_truth, load_mixture
from sds_agent.models import MixtureInput

REPO_ROOT = Path(__file__).resolve().parents[2]
MIXTURE_DIR = REPO_ROOT / "eval" / "mixtures"
GROUND_TRUTH_DIR = REPO_ROOT / "eval" / "ground_truth"

MIXTURE_FILES = sorted(MIXTURE_DIR.glob("*.yaml"))
GROUND_TRUTH_FILES = sorted(GROUND_TRUTH_DIR.glob("*.yaml"))


def test_mixture_files_exist() -> None:
    """The six evaluation mixtures are present."""
    assert len(MIXTURE_FILES) == 6


@pytest.mark.parametrize("path", MIXTURE_FILES, ids=lambda p: p.stem)
def test_mixture_loads(path: Path) -> None:
    """Every mixture file loads into MixtureInput."""
    mixture = load_mixture(path)
    assert isinstance(mixture, MixtureInput)
    assert mixture.components


@pytest.mark.parametrize("path", GROUND_TRUTH_FILES, ids=lambda p: p.stem)
def test_ground_truth_loads(path: Path) -> None:
    """Every ground-truth template loads, unfrozen and empty."""
    truth = load_ground_truth(path)
    assert isinstance(truth, GroundTruth)
    assert truth.frozen is False
    assert truth.expected.hazards == []


def test_ids_match_one_to_one() -> None:
    """The mixture and ground-truth directories cover the same ids."""
    mixture_ids = {p.stem for p in MIXTURE_FILES}
    truth_ids = {p.stem for p in GROUND_TRUTH_FILES}
    assert mixture_ids == truth_ids
    for path in GROUND_TRUTH_FILES:
        assert load_ground_truth(path).id == path.stem


def test_frozen_requires_sources() -> None:
    """Freezing without a source is rejected."""
    with pytest.raises(ValidationError, match="at least one source"):
        GroundTruth(
            id="m1_ethanol_70",
            frozen=True,
            frozen_at="2026-12-01T12:00:00",
            sources=[],
            expected={
                "hazards": [{"hazard_class": "flammable_liquid", "category": "2", "h_code": "H225"}]
            },
        )


def test_frozen_requires_frozen_at() -> None:
    """Freezing without a timestamp is rejected."""
    with pytest.raises(ValidationError, match="needs frozen_at"):
        GroundTruth(
            id="m1_ethanol_70",
            frozen=True,
            sources=[{"supplier": "Carl Roth", "jurisdiction": "EU CLP"}],
            expected={
                "hazards": [{"hazard_class": "flammable_liquid", "category": "2", "h_code": "H225"}]
            },
        )


def test_frozen_requires_hazards_or_a_note() -> None:
    """Freezing with no hazards needs a note saying the mixture is not classified."""
    kwargs = {
        "id": "m1_ethanol_70",
        "frozen": True,
        "frozen_at": "2026-12-01T12:00:00",
        "sources": [{"supplier": "Carl Roth", "jurisdiction": "EU CLP"}],
    }
    with pytest.raises(ValidationError, match="not classified"):
        GroundTruth(**kwargs)

    truth = GroundTruth(**kwargs, notes="Source SDS states the mixture is not classified.")
    assert truth.expected.hazards == []
