"""Aquatic summation with M-factors."""

import pytest

from sds_agent.models import HazardClass, MFactor, SubstanceRecord
from sds_agent.rule_engine import classify_hazards
from tests.unit.rule_engine.conftest import FIXTURE_SOURCE, classification, mixture, record


def aquatic(result, hazard_class: HazardClass):
    """The hazard for one aquatic class, if any."""
    found = [h for h in result.hazards if h.hazard_class == hazard_class]
    return found[0] if found else None


@pytest.mark.parametrize(
    ("concentration", "classified"),
    [(2.49, False), (2.5, True)],
)
def test_acute_1_with_m_factor_10(
    aquatic_acute_1_m10: SubstanceRecord,
    water: SubstanceRecord,
    concentration: float,
    classified: bool,
) -> None:
    """With M=10, 2.5% reaches the 25% summation threshold."""
    result = classify_hazards(
        mixture(("aquatic-1-m10", concentration), ("oxidane", 100 - concentration)),
        {"aquatic-1-m10": aquatic_acute_1_m10, "oxidane": water},
    )
    hazard = aquatic(result, HazardClass.AQUATIC_ACUTE)
    assert (hazard is not None) is classified
    if hazard is not None:
        assert hazard.h_code == "H400"
        assert hazard.category == "1"
        assert "10 x 2.5%/25%" in hazard.derivation.computation


def test_chronic_1_with_m_factor(
    aquatic_acute_1_m10: SubstanceRecord, water: SubstanceRecord
) -> None:
    """Chronic 1 uses the same M-factor weighting and gives H410."""
    result = classify_hazards(
        mixture(("aquatic-1-m10", 3.0), ("oxidane", 97.0)),
        {"aquatic-1-m10": aquatic_acute_1_m10, "oxidane": water},
    )
    hazard = aquatic(result, HazardClass.AQUATIC_CHRONIC)
    assert hazard is not None
    assert hazard.category == "1"
    assert hazard.h_code == "H410"


def test_chronic_2_from_ten_times_weighting(water: SubstanceRecord) -> None:
    """A Chronic 1 ingredient at 2.5% with M=1 reaches Chronic 2 via the 10x weight.

    Worked by hand: Chronic 1 contributes 10 x 2.5 = 25, which reaches the 25% threshold.
    """
    substance = record(
        "chronic-1",
        classifications=[classification(HazardClass.AQUATIC_CHRONIC, "1", "H410")],
    )
    result = classify_hazards(
        mixture(("chronic-1", 2.5), ("oxidane", 97.5)),
        {"chronic-1": substance, "oxidane": water},
    )
    hazard = aquatic(result, HazardClass.AQUATIC_CHRONIC)
    assert hazard is not None
    assert hazard.category == "2"
    assert hazard.h_code == "H411"


def test_chronic_3_and_4_bands(water: SubstanceRecord) -> None:
    """A Chronic 3 ingredient needs 25% for Chronic 3, and Chronic 4 sums unweighted."""
    chronic_3 = record(
        "chronic-3",
        classifications=[classification(HazardClass.AQUATIC_CHRONIC, "3", "H412")],
    )
    chronic_4 = record(
        "chronic-4",
        classifications=[classification(HazardClass.AQUATIC_CHRONIC, "4", "H413")],
    )
    at_3 = classify_hazards(
        mixture(("chronic-3", 25.0), ("oxidane", 75.0)),
        {"chronic-3": chronic_3, "oxidane": water},
    )
    hazard = aquatic(at_3, HazardClass.AQUATIC_CHRONIC)
    assert hazard is not None and hazard.h_code == "H412"

    at_4 = classify_hazards(
        mixture(("chronic-4", 30.0), ("oxidane", 70.0)),
        {"chronic-4": chronic_4, "oxidane": water},
    )
    hazard = aquatic(at_4, HazardClass.AQUATIC_CHRONIC)
    assert hazard is not None and hazard.h_code == "H413"


def test_missing_m_factor_defaults_to_one_with_a_gap(water: SubstanceRecord) -> None:
    """A Cat 1 ingredient without an M-factor is counted at M=1 and reported."""
    substance = record(
        "acute-1-no-m",
        classifications=[classification(HazardClass.AQUATIC_ACUTE, "1", "H400")],
    )
    result = classify_hazards(
        mixture(("acute-1-no-m", 25.0), ("oxidane", 75.0)),
        {"acute-1-no-m": substance, "oxidane": water},
    )
    hazard = aquatic(result, HazardClass.AQUATIC_ACUTE)
    assert hazard is not None
    assert any(gap.field == "m_factors" for gap in result.data_gaps)
    assert any("M=1 assumed" in (i.note or "") for i in hazard.derivation.inputs)


def test_cat1_relevance_cutoff_is_lower(water: SubstanceRecord) -> None:
    """Cat 1 ingredients count from 0.1%, so a high M-factor still bites at low concentration."""
    substance = record(
        "acute-1-m1000",
        classifications=[classification(HazardClass.AQUATIC_ACUTE, "1", "H400")],
        m_factors=[
            MFactor(hazard_class=HazardClass.AQUATIC_ACUTE, value=1000, source=FIXTURE_SOURCE)
        ],
    )
    result = classify_hazards(
        mixture(("acute-1-m1000", 0.1), ("oxidane", 99.9)),
        {"acute-1-m1000": substance, "oxidane": water},
    )
    hazard = aquatic(result, HazardClass.AQUATIC_ACUTE)
    assert hazard is not None
    assert pytest.approx(hazard.derivation.margin_pct, rel=1e-9) == 300.0
