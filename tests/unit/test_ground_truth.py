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
    """Every ground-truth record loads, frozen, sourced and complete.

    These were filled from real supplier SDSs and frozen. The model's own validator requires a
    frozen record to carry a source, a timestamp and expected hazards; this asserts the rest of
    what makes one usable as a reference: a product name, a dated source with a local PDF, the
    composition the SDS declared, and a label.
    """
    truth = load_ground_truth(path)
    assert isinstance(truth, GroundTruth)
    assert truth.frozen is True
    assert truth.frozen_at is not None
    assert truth.product_name, "a reference needs to name the product it describes"
    assert truth.expected.hazards, "a frozen record states what the SDS classified"
    assert truth.expected.signal_word in ("Danger", "Warning")
    assert truth.expected.pictograms
    assert truth.composition_from_sds, "Section 3 is what the mixture file is derived from"

    source = truth.sources[0]
    assert source.supplier
    assert source.jurisdiction == "EU CLP"
    assert source.sds_revision_date is not None
    assert source.url
    assert source.local_file and source.local_file.endswith(".pdf")


@pytest.mark.parametrize("path", GROUND_TRUTH_FILES, ids=lambda p: p.stem)
def test_the_source_pdf_is_on_disk(path: Path) -> None:
    """The PDF a record was read from must be findable, or the record cannot be rechecked.

    The PDFs are not committed, so this is skipped where they are absent rather than failing a
    clean checkout.
    """
    truth = load_ground_truth(path)
    pdf = path.parent / "sds" / str(truth.sources[0].local_file)
    if not pdf.parent.exists() or not any(pdf.parent.glob("*.pdf")):
        pytest.skip("supplier PDFs are not committed")
    assert pdf.exists(), f"{pdf} is named by the ground truth but not present"


@pytest.mark.parametrize("path", GROUND_TRUTH_FILES, ids=lambda p: p.stem)
def test_expected_hazards_are_internally_consistent(path: Path) -> None:
    """No duplicated H-code, and every hazard carries a category."""
    truth = load_ground_truth(path)
    codes = [hazard.h_code for hazard in truth.expected.hazards]
    assert len(codes) == len(set(codes)), f"duplicated H-code in {path.stem}"
    assert all(hazard.category for hazard in truth.expected.hazards)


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
