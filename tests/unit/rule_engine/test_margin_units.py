"""Every derivation says what its margin is measured in (#41).

``margin_pct`` carried two units under one name: a percentage of the threshold from the
summation rules, percentage points w/w from the single-component ones. The number was
therefore unreportable without a paragraph beside it, and two margins from different rules
could not be compared at all. These tests hold the unit to the rule that produced it.
"""

import pytest
from pydantic import ValidationError

from sds_agent.models import Derivation, DerivationInput, HazardClass, SubstanceRecord
from sds_agent.rule_engine import classify_hazards
from tests.unit.rule_engine.conftest import ate, classification, mixture, record, scl


def only(result, hazard_class: HazardClass):
    """The one hazard returned for a class."""
    found = [hazard for hazard in result.hazards if hazard.hazard_class == hazard_class]
    assert len(found) == 1, found
    return found[0]


def test_a_summation_rule_reports_a_percentage_of_its_threshold(water: SubstanceRecord) -> None:
    """Skin corrosion additivity compares a weighted sum with 1, so the unit is that ratio.

    10 % of an ingredient whose Cat 1 limit is 5 % gives a sum of 2.000, which is 100 % above
    the threshold — not 100 percentage points of anything.
    """
    corrosive = record(
        "caustic",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1A", "H314")],
        scls=[scl(HazardClass.SKIN_CORROSION_IRRITATION, "1A", 5.0)],
    )
    result = classify_hazards(
        mixture(("caustic", 10.0), ("oxidane", 90.0)),
        {"caustic": corrosive, "oxidane": water},
    )

    hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert hazard.derivation.margin_unit == "percent_of_threshold"
    assert pytest.approx(hazard.derivation.margin_pct, abs=1e-9) == 100.0
    assert "= 2.000 >= 1" in hazard.derivation.computation


def test_a_single_component_rule_reports_percentage_points(water: SubstanceRecord) -> None:
    """A carcinogen is classified by one ingredient against its own limit.

    0.5 % against the 0.1 % generic limit is +0.4 percentage points w/w, which is the quantity
    a reformulation would move; as a percentage of the limit it would read +400.
    """
    carcinogen = record(
        "carc", classifications=[classification(HazardClass.CARCINOGENICITY, "1B", "H350")]
    )
    result = classify_hazards(
        mixture(("carc", 0.5), ("oxidane", 99.5)), {"carc": carcinogen, "oxidane": water}
    )

    hazard = only(result, HazardClass.CARCINOGENICITY)
    assert hazard.derivation.margin_unit == "percentage_points"
    assert pytest.approx(hazard.derivation.margin_pct, abs=1e-9) == 0.4


def test_the_ate_rule_reports_its_own_unit(water: SubstanceRecord) -> None:
    """A lower ATE is more hazardous, so the margin's denominator is the estimate.

    ``(cutoff / ATE_mix - 1) x 100`` is not a percentage of the threshold, and calling it one
    would make two margins look comparable when they are not. It gets its own unit.
    """
    toxic = record(
        "toxic",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_ORAL, "3", "H301")],
        ates=[ate("oral", 100.0, "mg/kg")],
    )
    result = classify_hazards(
        mixture(("toxic", 50.0), ("oxidane", 50.0)), {"toxic": toxic, "oxidane": water}
    )

    hazard = only(result, HazardClass.ACUTE_TOXICITY_ORAL)
    assert hazard.derivation.margin_unit == "percent_of_estimate"
    assert hazard.derivation.margin_pct is not None
    assert "ATE_mix" in hazard.derivation.computation


def test_a_rule_with_no_threshold_says_the_margin_does_not_apply(
    water: SubstanceRecord,
) -> None:
    """Flammability is estimated from the most severe component's own category.

    There is no threshold the result was compared with, so there is no margin — and that is
    recorded as a unit of its own rather than left as a bare None for a reader to interpret.
    """
    flammable = record(
        "flam", classifications=[classification(HazardClass.FLAMMABLE_LIQUID, "2", "H225")]
    )
    result = classify_hazards(
        mixture(("flam", 70.0), ("oxidane", 30.0)), {"flam": flammable, "oxidane": water}
    )

    hazard = only(result, HazardClass.FLAMMABLE_LIQUID)
    assert hazard.derivation.margin_pct is None
    assert hazard.derivation.margin_unit == "not_applicable"


def test_the_eye_damage_implied_by_skin_cat_1_has_no_margin(water: SubstanceRecord) -> None:
    """It is carried from another hazard, not computed against anything."""
    corrosive = record(
        "caustic",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1A", "H314")],
        scls=[scl(HazardClass.SKIN_CORROSION_IRRITATION, "1A", 5.0)],
    )
    result = classify_hazards(
        mixture(("caustic", 10.0), ("oxidane", 90.0)),
        {"caustic": corrosive, "oxidane": water},
    )

    hazard = only(result, HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION)
    assert hazard.derivation.margin_unit == "not_applicable"
    assert hazard.derivation.margin_pct is None


def test_a_derivation_cannot_be_built_without_a_unit() -> None:
    """The field is required, because there is no unit a wrong guess would be harmless in."""
    with pytest.raises(ValidationError, match="margin_unit"):
        Derivation(
            rule_id="test.rule",
            inputs=[DerivationInput(component="x", category=None, concentration_pct=1.0)],
            computation="1% >= 0.5%",
            citation="UN GHS Rev.11 §3.2.3.3",
            margin_pct=0.5,
        )  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("margin", "unit", "because"),
    [
        (None, "percent_of_threshold", "a unit with nothing to measure"),
        (0.5, "not_applicable", "a margin the unit says does not exist"),
    ],
)
def test_the_margin_and_its_unit_must_agree(margin: float | None, unit: str, because: str) -> None:
    """The two fields are one fact, so they are validated together."""
    with pytest.raises(ValidationError):
        Derivation(
            rule_id="test.rule",
            inputs=[],
            computation="computed",
            citation="UN GHS Rev.11 §3.2.3.3",
            margin_pct=margin,
            margin_unit=unit,  # type: ignore[arg-type]
        )
