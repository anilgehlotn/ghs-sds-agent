"""Flammable liquids, and the classes that need mixture testing."""

import pytest

from sds_agent.models import HazardClass, SubstanceRecord
from sds_agent.rule_engine import MixtureTestData, classify_hazards
from tests.unit.rule_engine.conftest import FIXTURE_SOURCE, classification, mixture, record


def flammable(result):
    """The flammable liquid hazard, if any."""
    found = [h for h in result.hazards if h.hazard_class == HazardClass.FLAMMABLE_LIQUID]
    return found[0] if found else None


@pytest.mark.parametrize(
    ("flash_point", "boiling_point", "expected"),
    [
        (10.0, 30.0, "1"),
        (10.0, 36.0, "2"),
        (22.9, 100.0, "2"),
        (23.0, 100.0, "3"),
        (60.0, 200.0, "3"),
        (60.1, 200.0, None),
    ],
)
def test_measured_flash_point_bands(
    water: SubstanceRecord,
    flash_point: float,
    boiling_point: float,
    expected: str | None,
) -> None:
    """Measured flash point and boiling point decide the category outright."""
    test_data = MixtureTestData(
        flash_point_c=flash_point, initial_boiling_point_c=boiling_point, source=FIXTURE_SOURCE
    )
    result = classify_hazards(mixture(("oxidane", 100.0)), {"oxidane": water}, test_data)
    hazard = flammable(result)
    if expected is None:
        assert hazard is None
    else:
        assert hazard is not None
        assert hazard.category == expected
        assert hazard.h_code == {"1": "H224", "2": "H225", "3": "H226"}[expected]
        assert hazard.confidence == "high"


def test_measured_flash_point_without_boiling_point(water: SubstanceRecord) -> None:
    """Without the boiling point the more severe Cat 1 is assigned, at low confidence.

    A flash point below 23 C is either Cat 1 or Cat 2 depending on the initial boiling point,
    so the engine takes the worse option rather than under-classifying, and asks for the
    measurement.
    """
    test_data = MixtureTestData(flash_point_c=10.0, source=FIXTURE_SOURCE)
    result = classify_hazards(mixture(("oxidane", 100.0)), {"oxidane": water}, test_data)
    hazard = flammable(result)
    assert hazard is not None
    assert hazard.category == "1"
    assert hazard.h_code == "H224"
    assert hazard.confidence == "low"
    assert "more severe of the two possibilities" in hazard.derivation.computation
    gaps = [gap for gap in result.data_gaps if gap.field == "initial_boiling_point_c"]
    assert len(gaps) == 1
    assert "measure the initial boiling point" in gaps[0].recommendation


def test_estimate_from_components_is_low_confidence(
    flammable_liquid_2: SubstanceRecord,
    flammable_liquid_3: SubstanceRecord,
    water: SubstanceRecord,
) -> None:
    """Without test data the most severe component category is used, flagged low with a gap."""
    result = classify_hazards(
        mixture(("flam-2", 20.0), ("flam-3", 20.0), ("oxidane", 60.0)),
        {"flam-2": flammable_liquid_2, "flam-3": flammable_liquid_3, "oxidane": water},
    )
    hazard = flammable(result)
    assert hazard is not None
    assert hazard.category == "2"
    assert hazard.h_code == "H225"
    assert hazard.confidence == "low"
    assert hazard.derivation.margin_pct is None
    assert any(gap.field == "flash_point_c" for gap in result.data_gaps)


def test_estimate_ignores_traces(
    flammable_liquid_2: SubstanceRecord, water: SubstanceRecord
) -> None:
    """A flammable component below 1% is not used for the estimate."""
    result = classify_hazards(
        mixture(("flam-2", 0.5), ("oxidane", 99.5)),
        {"flam-2": flammable_liquid_2, "oxidane": water},
    )
    assert flammable(result) is None


def test_oxidising_and_metal_corrosive_are_reported_not_classified(
    water: SubstanceRecord,
) -> None:
    """These classes need mixture testing, so they produce gaps instead of hazards."""
    oxidiser = record(
        "oxidiser",
        classifications=[classification(HazardClass.OXIDISING_LIQUID, "2", "H272")],
    )
    corrosive = record(
        "metal-corrosive",
        classifications=[classification(HazardClass.CORROSIVE_TO_METALS, "1", "H290")],
    )
    result = classify_hazards(
        mixture(("oxidiser", 30.0), ("metal-corrosive", 30.0), ("oxidane", 40.0)),
        {"oxidiser": oxidiser, "metal-corrosive": corrosive, "oxidane": water},
    )
    classes = {h.hazard_class for h in result.hazards}
    assert HazardClass.OXIDISING_LIQUID not in classes
    assert HazardClass.CORROSIVE_TO_METALS not in classes
    fields = {gap.field for gap in result.data_gaps}
    assert "oxidising_liquid" in fields
    assert "corrosive_to_metals" in fields
