"""The ATE_mix additivity formula, with the arithmetic worked out by hand in each test."""

import pytest

from sds_agent.models import HazardClass, SubstanceRecord
from sds_agent.rule_engine import classify_hazards
from tests.unit.rule_engine.conftest import ate, classification, mixture, record


def oral(result) -> object | None:
    """The oral acute toxicity hazard, if any."""
    found = [h for h in result.hazards if h.hazard_class == HazardClass.ACUTE_TOXICITY_ORAL]
    return found[0] if found else None


def test_converted_ate_from_category(acute_oral_3: SubstanceRecord, water: SubstanceRecord) -> None:
    """Cat 3 oral with no measured ATE uses the converted value of 100 mg/kg.

    Worked by hand: 10% at ATE 100 gives sum = 10/100 = 0.1, so ATE_mix = 100/0.1 = 1000 mg/kg.
    1000 is above the Cat 3 cut-off of 300 and at or below the Cat 4 cut-off of 2000, so the
    mixture is Cat 4 (H302).
    """
    result = classify_hazards(
        mixture(("acute-oral-3", 10.0), ("oxidane", 90.0)),
        {"acute-oral-3": acute_oral_3, "oxidane": water},
    )
    hazard = oral(result)
    assert hazard is not None
    assert hazard.category == "4"
    assert hazard.h_code == "H302"
    assert "ATE_mix = 1000" in hazard.derivation.computation
    # margin: cut-off 2000 / ATE_mix 1000 - 1 = 1.0 -> 100%
    assert pytest.approx(hazard.derivation.margin_pct, rel=1e-9) == 100.0


def test_measured_ate_is_preferred(
    acute_oral_measured: SubstanceRecord, water: SubstanceRecord
) -> None:
    """A measured ATE of 200 mg/kg is used instead of the converted 100 mg/kg.

    Worked by hand: 50/200 = 0.25, ATE_mix = 100/0.25 = 400 mg/kg, which is Cat 4.
    """
    result = classify_hazards(
        mixture(("acute-oral-measured", 50.0), ("oxidane", 50.0)),
        {"acute-oral-measured": acute_oral_measured, "oxidane": water},
    )
    hazard = oral(result)
    assert hazard is not None
    assert hazard.category == "4"
    assert "ATE_mix = 400" in hazard.derivation.computation
    assert any("measured ATE" in (i.note or "") for i in hazard.derivation.inputs)


def test_two_ingredients_sum(water: SubstanceRecord) -> None:
    """Two toxic ingredients add up in 1/ATE.

    Worked by hand: 20% at ATE 50 and 30% at ATE 500 give 20/50 + 30/500 = 0.4 + 0.06 = 0.46,
    so ATE_mix = 100/0.46 = 217.4 mg/kg, which is at or below the Cat 3 cut-off of 300 (H301).
    """
    strong = record(
        "strong",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_ORAL, "2", "H300")],
        ates=[ate("oral", 50.0, "mg/kg")],
    )
    weak = record(
        "weak",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_ORAL, "4", "H302")],
        ates=[ate("oral", 500.0, "mg/kg")],
    )
    result = classify_hazards(
        mixture(("strong", 20.0), ("weak", 30.0), ("oxidane", 50.0)),
        {"strong": strong, "weak": weak, "oxidane": water},
    )
    hazard = oral(result)
    assert hazard is not None
    assert hazard.category == "3"
    assert hazard.h_code == "H301"
    assert "=> ATE_mix = 217.4" in hazard.derivation.computation


def test_unknown_ingredients_adjust_the_formula(
    unresolved: SubstanceRecord, water: SubstanceRecord
) -> None:
    """Unknown ingredients at or above 10% reduce the numerator from 100 to 100 - C_unknown.

    Worked by hand: 20% at ATE 50 gives sum = 0.4. With 30% unknown the numerator is 70, so
    ATE_mix = 70/0.4 = 175 mg/kg (Cat 3) instead of 100/0.4 = 250 mg/kg (also Cat 3, but a
    smaller margin).
    """
    strong = record(
        "strong",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_ORAL, "2", "H300")],
        ates=[ate("oral", 50.0, "mg/kg")],
    )
    result = classify_hazards(
        mixture(("strong", 20.0), ("unobtainium", 30.0), ("oxidane", 50.0)),
        {"strong": strong, "unobtainium": unresolved, "oxidane": water},
    )
    hazard = oral(result)
    assert hazard is not None
    assert "70/ATE_mix" in hazard.derivation.computation
    assert "ATE_mix = 175" in hazard.derivation.computation
    assert hazard.derivation.rule_id == "acute_tox.ate_mix_unknown_adjusted"
    assert any(gap.field == "acute_toxicity_estimates" for gap in result.data_gaps)


def test_small_unknown_fraction_does_not_adjust(
    unresolved: SubstanceRecord, water: SubstanceRecord
) -> None:
    """Below 10% unknown, the numerator stays at 100."""
    strong = record(
        "strong",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_ORAL, "2", "H300")],
        ates=[ate("oral", 50.0, "mg/kg")],
    )
    result = classify_hazards(
        mixture(("strong", 20.0), ("unobtainium", 5.0), ("oxidane", 75.0)),
        {"strong": strong, "unobtainium": unresolved, "oxidane": water},
    )
    hazard = oral(result)
    assert hazard is not None
    assert "100/ATE_mix" in hazard.derivation.computation
    assert hazard.derivation.rule_id == "acute_tox.ate_mix"


def test_not_classified_above_cat4_cutoff(water: SubstanceRecord) -> None:
    """An ATE_mix above the Cat 4 cut-off is not classified at all.

    Worked by hand: 2% at ATE 500 gives 0.004, so ATE_mix = 25000 mg/kg, far above 2000.
    """
    weak = record(
        "weak",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_ORAL, "4", "H302")],
        ates=[ate("oral", 500.0, "mg/kg")],
    )
    result = classify_hazards(
        mixture(("weak", 2.0), ("oxidane", 98.0)), {"weak": weak, "oxidane": water}
    )
    assert oral(result) is None


def test_inhalation_vapour_assumption_is_medium_confidence(water: SubstanceRecord) -> None:
    """A non-gas component converted from category uses the vapour table, and says so.

    Worked by hand: Cat 3 vapour converts to 3 mg/L; 50/3 = 16.67, so ATE_mix = 6 mg/L, which
    is at or below the vapour Cat 3 cut-off of 10 (H331).
    """
    substance = record(
        "vapourous",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_INHALATION, "3", "H331")],
        physical_state="liquid",
    )
    result = classify_hazards(
        mixture(("vapourous", 50.0), ("oxidane", 50.0)),
        {"vapourous": substance, "oxidane": water},
    )
    hazard = [h for h in result.hazards if h.hazard_class == HazardClass.ACUTE_TOXICITY_INHALATION][
        0
    ]
    assert hazard.category == "3"
    assert hazard.h_code == "H331"
    assert hazard.confidence == "medium"
    assert "vapour conversion table is assumed" in " ".join(
        i.note or "" for i in hazard.derivation.inputs
    )


def test_water_contributes_nothing_and_no_gap(water: SubstanceRecord) -> None:
    """A resolved substance with no classifications is known not classified, not unknown."""
    strong = record(
        "strong",
        classifications=[classification(HazardClass.ACUTE_TOXICITY_ORAL, "2", "H300")],
        ates=[ate("oral", 50.0, "mg/kg")],
    )
    result = classify_hazards(
        mixture(("strong", 20.0), ("oxidane", 80.0)),
        {"strong": strong, "oxidane": water},
    )
    hazard = oral(result)
    assert hazard is not None
    assert [i.component for i in hazard.derivation.inputs] == ["strong"]
    assert result.data_gaps == []
