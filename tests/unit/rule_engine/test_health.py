"""Threshold, additivity and SCL behaviour for the health hazard classes."""

import pytest

from sds_agent.models import HazardClass, SubstanceRecord
from sds_agent.rule_engine import classify_hazards, rules
from sds_agent.rule_engine.engine import ClassificationResult
from tests.unit.rule_engine.conftest import classification, mixture, record, scl


def hazard_for(result: ClassificationResult, hazard_class: HazardClass) -> list:
    """Every hazard returned for one class."""
    return [h for h in result.hazards if h.hazard_class == hazard_class]


def only(result: ClassificationResult, hazard_class: HazardClass):
    """The single hazard returned for one class, or None."""
    found = hazard_for(result, hazard_class)
    assert len(found) <= 1, f"expected at most one {hazard_class}, got {len(found)}"
    return found[0] if found else None


# --------------------------------------------------------------------------------------
# Skin corrosion / irritation
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("concentration", "expected_category"),
    [(4.99, "2"), (5.0, "1B")],
)
def test_skin_cat1_threshold(
    skin_corr_1b: SubstanceRecord,
    water: SubstanceRecord,
    concentration: float,
    expected_category: str,
) -> None:
    """A single Cat 1B ingredient reaches mixture Cat 1 at exactly 5%."""
    result = classify_hazards(
        mixture(("skin-corr-1b", concentration), ("oxidane", 100 - concentration)),
        {"skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert hazard is not None
    assert hazard.category == expected_category


def test_skin_cat1_subcategory_1a_wins(
    skin_corr_1a: SubstanceRecord, skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """1A ingredients reaching the limit on their own give sub-category 1A."""
    result = classify_hazards(
        mixture(("skin-corr-1a", 5.0), ("skin-corr-1b", 1.0), ("oxidane", 94.0)),
        {"skin-corr-1a": skin_corr_1a, "skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert hazard is not None
    assert hazard.category == "1A"
    assert hazard.h_code == "H314"


def test_skin_cat1_subcategory_falls_to_1b(
    skin_corr_1a: SubstanceRecord, skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """1A alone short of the limit but 1A+1B reaching it gives sub-category 1B."""
    result = classify_hazards(
        mixture(("skin-corr-1a", 2.0), ("skin-corr-1b", 3.0), ("oxidane", 95.0)),
        {"skin-corr-1a": skin_corr_1a, "skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert hazard is not None
    assert hazard.category == "1B"


def test_skin_cat2_ten_times_weighting_equivalence(
    skin_corr_1b: SubstanceRecord, skin_irrit_2: SubstanceRecord, water: SubstanceRecord
) -> None:
    """1% of a Cat 1 ingredient weighs the same as 10% of a Cat 2 one: both reach Cat 2."""
    from_cat1 = classify_hazards(
        mixture(("skin-corr-1b", 1.0), ("oxidane", 99.0)),
        {"skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    from_cat2 = classify_hazards(
        mixture(("skin-irrit-2", 10.0), ("oxidane", 90.0)),
        {"skin-irrit-2": skin_irrit_2, "oxidane": water},
    )
    for result in (from_cat1, from_cat2):
        hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
        assert hazard is not None
        assert hazard.category == "2"
        assert hazard.h_code == "H315"
        assert pytest.approx(hazard.derivation.margin_pct, abs=1e-9) == 0.0


def test_skin_cat2_additivity_across_ingredients(
    skin_corr_1b: SubstanceRecord, skin_irrit_2: SubstanceRecord, water: SubstanceRecord
) -> None:
    """Contributions add up: 1% Cat 1 (limit 1%) + 5% Cat 2 (limit 10%) = 1.5."""
    substances = {
        "skin-corr-1b": skin_corr_1b,
        "skin-irrit-2": skin_irrit_2,
        "oxidane": water,
    }
    result = classify_hazards(
        mixture(("skin-corr-1b", 1.0), ("skin-irrit-2", 5.0), ("oxidane", 94.0)), substances
    )
    hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert hazard is not None
    assert hazard.category == "2"
    assert pytest.approx(hazard.derivation.margin_pct, abs=1e-9) == 50.0


def test_skin_cat2_just_below_threshold(
    skin_irrit_2: SubstanceRecord, water: SubstanceRecord
) -> None:
    """A Cat 2 ingredient one notch below its limit does not classify."""
    result = classify_hazards(
        mixture(("skin-irrit-2", 9.9), ("oxidane", 90.1)),
        {"skin-irrit-2": skin_irrit_2, "oxidane": water},
    )
    assert only(result, HazardClass.SKIN_CORROSION_IRRITATION) is None


def test_ingredient_below_one_percent_is_not_relevant(
    skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """The 1% relevance cut-off excludes a Cat 1 ingredient at 0.9%."""
    result = classify_hazards(
        mixture(("skin-corr-1b", 0.9), ("oxidane", 99.1)),
        {"skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    assert only(result, HazardClass.SKIN_CORROSION_IRRITATION) is None


@pytest.mark.parametrize(
    ("concentration", "expected_category"),
    [(10.0, "2"), (24.0, "2"), (25.0, "1B")],
)
def test_scl_overrides_generic_limit(
    hydrogen_chloride: SubstanceRecord,
    water: SubstanceRecord,
    concentration: float,
    expected_category: str,
) -> None:
    """With SCLs of 25% for Cat 1B and 10% for Cat 2, the generic 5% limit does not apply."""
    result = classify_hazards(
        mixture(("chlorane", concentration), ("oxidane", 100 - concentration)),
        {"chlorane": hydrogen_chloride, "oxidane": water},
    )
    hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert hazard is not None
    assert hazard.category == expected_category


# --------------------------------------------------------------------------------------
# Eye damage / irritation
# --------------------------------------------------------------------------------------


def test_eye_cat1_from_skin_cat1_ingredients(
    skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """Skin Cat 1 ingredients count toward eye Cat 1 at the 3% generic limit."""
    result = classify_hazards(
        mixture(("skin-corr-1b", 3.0), ("oxidane", 97.0)),
        {"skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    hazard = only(result, HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION)
    assert hazard is not None
    assert hazard.category == "1"
    assert hazard.h_code == "H318"


def test_skin_cat1_implies_eye_cat1_in_the_classification(
    skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """A skin corrosive mixture is classified for serious eye damage too.

    Something that destroys skin destroys the eye, and the classification has to say so even
    though the label will not repeat it.
    """
    result = classify_hazards(
        mixture(("skin-corr-1b", 10.0), ("oxidane", 90.0)),
        {"skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    skin = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert skin is not None
    assert skin.h_code == "H314"

    eye = only(result, HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION)
    assert eye is not None, "Skin Corr. Cat 1 implies Eye Dam. Cat 1"
    assert eye.category == "1"
    assert eye.h_code == "H318"


def test_the_implied_eye_hazard_says_where_it_came_from(
    skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """The derivation names the implication and cites the provision for it."""
    result = classify_hazards(
        mixture(("skin-corr-1b", 10.0), ("oxidane", 90.0)),
        {"skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    eye = only(result, HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION)
    assert eye is not None
    assert eye.derivation.rule_id == rules.EYE_IMPLIED_BY_SKIN_RULE.rule_id
    assert eye.derivation.citation == rules.EYE_IMPLIED_BY_SKIN_RULE.citation
    assert "3.3.2.5" in eye.derivation.citation
    notes = [i.note for i in eye.derivation.inputs if i.note]
    assert notes == [rules.EYE_IMPLIED_BY_SKIN_NOTE]
    assert notes == ["implied by Skin Corr. Cat 1"]
    assert "Skin Corr. 1B" in eye.derivation.computation


def test_only_one_eye_cat1_hazard_is_produced(
    skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """The additivity route stands down, so H318 is not classified twice.

    Both routes reach Eye Dam. 1 for a skin corrosive mixture: the implication directly, and
    Table 3.3.3 by counting skin Cat 1 ingredients as eye Cat 1 ones.
    """
    result = classify_hazards(
        mixture(("skin-corr-1b", 10.0), ("oxidane", 90.0)),
        {"skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    eye_hazards = [
        h for h in result.hazards if h.hazard_class is HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION
    ]
    assert len(eye_hazards) == 1
    assert [h.h_code for h in result.hazards].count("H318") == 1


def test_the_skin_derivation_records_what_it_carried(
    skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """The skin result notes that it brought the eye classification with it.

    The note has to be clear that the omission is the label's, not the classification's: that
    conflation is what previously left H318 out of the classification altogether.
    """
    result = classify_hazards(
        mixture(("skin-corr-1b", 10.0), ("oxidane", 90.0)),
        {"skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    skin = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert skin is not None
    notes = [i.note for i in skin.derivation.inputs if i.note]
    assert any("classified as such" in note for note in notes)
    assert any("omitted from the label" in note for note in notes)
    assert not any("not listed separately" in note for note in notes)


def test_the_label_still_omits_h318_beside_h314(
    skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """The redundancy rule is unchanged: H314 covers H318 on the label."""
    from sds_agent.rule_engine import build_mixture_classification

    result = classify_hazards(
        mixture(("skin-corr-1b", 10.0), ("oxidane", 90.0)),
        {"skin-corr-1b": skin_corr_1b, "oxidane": water},
    )
    classification, notes = build_mixture_classification(result)

    classified = {h.h_code for h in classification.hazards}
    labelled = {s.code for s in classification.label.hazard_statements}
    assert {"H314", "H318"} <= classified
    assert "H314" in labelled
    assert "H318" not in labelled, "the label drops it; the classification keeps it"
    assert any("H318 omitted" in note and "H314 is present" in note for note in notes)


def test_eye_scl_keeps_hydrogen_chloride_at_cat2(
    hydrogen_chloride: SubstanceRecord, water: SubstanceRecord
) -> None:
    """At 10% the eye SCL gives Cat 2, not Cat 1 from the generic 3% limit."""
    result = classify_hazards(
        mixture(("chlorane", 10.0), ("oxidane", 90.0)),
        {"chlorane": hydrogen_chloride, "oxidane": water},
    )
    hazard = only(result, HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION)
    assert hazard is not None
    assert hazard.category == "2"
    assert hazard.h_code == "H319"


# --------------------------------------------------------------------------------------
# CMR and sensitisation cut-offs
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("concentration", "classified"),
    [(0.09, False), (0.10, True)],
)
def test_carcinogen_1b_threshold(
    carcinogen_1b: SubstanceRecord,
    water: SubstanceRecord,
    concentration: float,
    classified: bool,
) -> None:
    """Carc. 1B classifies the mixture from 0.1%."""
    result = classify_hazards(
        mixture(("carc-1b", concentration), ("oxidane", 100 - concentration)),
        {"carc-1b": carcinogen_1b, "oxidane": water},
    )
    hazard = only(result, HazardClass.CARCINOGENICITY)
    assert (hazard is not None) is classified
    if hazard is not None:
        assert hazard.h_code == "H350"
        assert hazard.category == "1B"


@pytest.mark.parametrize(
    ("concentration", "classified"),
    [(0.29, False), (0.30, True)],
)
def test_reproductive_toxicity_threshold_and_suffix(
    reprotoxin_1b: SubstanceRecord,
    water: SubstanceRecord,
    concentration: float,
    classified: bool,
) -> None:
    """Repr. 1B classifies from 0.3% and the suffixed H-code is carried through."""
    result = classify_hazards(
        mixture(("repr-1b", concentration), ("oxidane", 100 - concentration)),
        {"repr-1b": reprotoxin_1b, "oxidane": water},
    )
    hazard = only(result, HazardClass.REPRODUCTIVE_TOXICITY)
    assert (hazard is not None) is classified
    if hazard is not None:
        assert hazard.h_code == "H360FD"


@pytest.mark.parametrize(
    ("category", "concentration", "classified"),
    [("1A", 0.09, False), ("1A", 0.10, True), ("1B", 0.99, False), ("1B", 1.00, True)],
)
def test_skin_sensitisation_thresholds(
    water: SubstanceRecord, category: str, concentration: float, classified: bool
) -> None:
    """Skin Sens. 1A classifies from 0.1%, 1B from 1.0%."""
    sensitiser = record(
        "sens",
        classifications=[classification(HazardClass.SKIN_SENSITISATION, category, "H317")],
    )
    result = classify_hazards(
        mixture(("sens", concentration), ("oxidane", 100 - concentration)),
        {"sens": sensitiser, "oxidane": water},
    )
    hazard = only(result, HazardClass.SKIN_SENSITISATION)
    assert (hazard is not None) is classified
    if hazard is not None:
        assert hazard.h_code == "H317"


def test_mutagen_cat2_threshold(water: SubstanceRecord) -> None:
    """Muta. 2 classifies from 1.0%."""
    mutagen = record(
        "muta-2",
        classifications=[classification(HazardClass.GERM_CELL_MUTAGENICITY, "2", "H341")],
    )
    below = classify_hazards(
        mixture(("muta-2", 0.99), ("oxidane", 99.01)), {"muta-2": mutagen, "oxidane": water}
    )
    at = classify_hazards(
        mixture(("muta-2", 1.0), ("oxidane", 99.0)), {"muta-2": mutagen, "oxidane": water}
    )
    assert only(below, HazardClass.GERM_CELL_MUTAGENICITY) is None
    hazard = only(at, HazardClass.GERM_CELL_MUTAGENICITY)
    assert hazard is not None and hazard.h_code == "H341"


def test_respiratory_sensitisation_uses_its_own_class(water: SubstanceRecord) -> None:
    """Resp. Sens. 1 gives H334."""
    sensitiser = record(
        "resp-sens",
        classifications=[classification(HazardClass.RESPIRATORY_SENSITISATION, "1", "H334")],
    )
    result = classify_hazards(
        mixture(("resp-sens", 1.0), ("oxidane", 99.0)),
        {"resp-sens": sensitiser, "oxidane": water},
    )
    hazard = only(result, HazardClass.RESPIRATORY_SENSITISATION)
    assert hazard is not None and hazard.h_code == "H334"


def test_cmr_scl_overrides_generic_cut_off(water: SubstanceRecord) -> None:
    """An SCL above the generic cut-off keeps the mixture unclassified."""
    carcinogen = record(
        "carc-scl",
        classifications=[classification(HazardClass.CARCINOGENICITY, "1B", "H350")],
        scls=[scl(HazardClass.CARCINOGENICITY, "1B", 1.0)],
    )
    result = classify_hazards(
        mixture(("carc-scl", 0.5), ("oxidane", 99.5)),
        {"carc-scl": carcinogen, "oxidane": water},
    )
    assert only(result, HazardClass.CARCINOGENICITY) is None


# --------------------------------------------------------------------------------------
# STOT
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("concentration", "expected"),
    [(0.99, None), (1.0, "2"), (9.99, "2"), (10.0, "1")],
)
def test_stot_se_bands(water: SubstanceRecord, concentration: float, expected: str | None) -> None:
    """A Cat 1 ingredient gives mixture Cat 2 from 1% and Cat 1 from 10%."""
    substance = record(
        "stot-se-1",
        classifications=[classification(HazardClass.STOT_SINGLE_EXPOSURE, "1", "H370")],
    )
    result = classify_hazards(
        mixture(("stot-se-1", concentration), ("oxidane", 100 - concentration)),
        {"stot-se-1": substance, "oxidane": water},
    )
    hazards = hazard_for(result, HazardClass.STOT_SINGLE_EXPOSURE)
    if expected is None:
        assert hazards == []
    else:
        assert [h.category for h in hazards] == [expected]
        assert hazards[0].h_code == {"1": "H370", "2": "H371"}[expected]


def test_stot_se_cat3_effects_tracked_separately(water: SubstanceRecord) -> None:
    """H335 and H336 are summed independently against the 20% limit."""
    irritant = record(
        "irritant",
        classifications=[classification(HazardClass.STOT_SINGLE_EXPOSURE, "3", "H335")],
    )
    narcotic = record(
        "narcotic",
        classifications=[classification(HazardClass.STOT_SINGLE_EXPOSURE, "3", "H336")],
    )
    substances = {"irritant": irritant, "narcotic": narcotic, "oxidane": water}

    both = classify_hazards(
        mixture(("irritant", 20.0), ("narcotic", 20.0), ("oxidane", 60.0)), substances
    )
    assert sorted(h.h_code for h in hazard_for(both, HazardClass.STOT_SINGLE_EXPOSURE)) == [
        "H335",
        "H336",
    ]

    one_only = classify_hazards(
        mixture(("irritant", 20.0), ("narcotic", 19.0), ("oxidane", 61.0)), substances
    )
    assert [h.h_code for h in hazard_for(one_only, HazardClass.STOT_SINGLE_EXPOSURE)] == ["H335"]

    split = classify_hazards(
        mixture(("irritant", 10.0), ("narcotic", 10.0), ("oxidane", 80.0)), substances
    )
    assert hazard_for(split, HazardClass.STOT_SINGLE_EXPOSURE) == []


def test_stot_re_bands(water: SubstanceRecord) -> None:
    """STOT RE follows the same bands with H372 and H373."""
    substance = record(
        "stot-re-1",
        classifications=[classification(HazardClass.STOT_REPEATED_EXPOSURE, "1", "H372")],
    )
    substances = {"stot-re-1": substance, "oxidane": water}
    cat2 = classify_hazards(mixture(("stot-re-1", 5.0), ("oxidane", 95.0)), substances)
    cat1 = classify_hazards(mixture(("stot-re-1", 10.0), ("oxidane", 90.0)), substances)
    assert only(cat2, HazardClass.STOT_REPEATED_EXPOSURE).h_code == "H373"
    assert only(cat1, HazardClass.STOT_REPEATED_EXPOSURE).h_code == "H372"


# --------------------------------------------------------------------------------------
# Aspiration
# --------------------------------------------------------------------------------------


def test_aspiration_needs_sum_and_viscosity(water: SubstanceRecord) -> None:
    """Below 10% there is no aspiration hazard, whatever the viscosity."""
    from sds_agent.rule_engine import MixtureTestData
    from tests.unit.rule_engine.conftest import FIXTURE_SOURCE

    substance = record(
        "asp-1", classifications=[classification(HazardClass.ASPIRATION_HAZARD, "1", "H304")]
    )
    substances = {"asp-1": substance, "oxidane": water}
    thin = MixtureTestData(kinematic_viscosity_mm2_s_40c=5.0, source=FIXTURE_SOURCE)

    below = classify_hazards(mixture(("asp-1", 9.9), ("oxidane", 90.1)), substances, thin)
    assert only(below, HazardClass.ASPIRATION_HAZARD) is None

    at = classify_hazards(mixture(("asp-1", 10.0), ("oxidane", 90.0)), substances, thin)
    hazard = only(at, HazardClass.ASPIRATION_HAZARD)
    assert hazard is not None
    assert hazard.h_code == "H304"
    assert hazard.confidence == "high"

    thick = MixtureTestData(kinematic_viscosity_mm2_s_40c=21.0, source=FIXTURE_SOURCE)
    viscous = classify_hazards(mixture(("asp-1", 50.0), ("oxidane", 50.0)), substances, thick)
    assert only(viscous, HazardClass.ASPIRATION_HAZARD) is None


def test_aspiration_without_viscosity_is_medium_confidence(water: SubstanceRecord) -> None:
    """An unknown viscosity still classifies, but with a gap and a stated assumption."""
    substance = record(
        "asp-1", classifications=[classification(HazardClass.ASPIRATION_HAZARD, "1", "H304")]
    )
    result = classify_hazards(
        mixture(("asp-1", 50.0), ("oxidane", 50.0)),
        {"asp-1": substance, "oxidane": water},
    )
    hazard = only(result, HazardClass.ASPIRATION_HAZARD)
    assert hazard is not None
    assert hazard.confidence == "medium"
    assert "assumed" in hazard.derivation.computation
    assert any(gap.field == "kinematic_viscosity_mm2_s_40c" for gap in result.data_gaps)


def test_eye_irrit_2_ingredient_at_generic_limit(water: SubstanceRecord) -> None:
    """An Eye Irrit. 2 ingredient needs 10% of its own to classify the mixture Cat 2."""
    irritant = record(
        "eye-irrit-2",
        classifications=[classification(HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "2", "H319")],
    )
    substances = {"eye-irrit-2": irritant, "oxidane": water}

    below = classify_hazards(mixture(("eye-irrit-2", 9.9), ("oxidane", 90.1)), substances)
    assert only(below, HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION) is None

    at = classify_hazards(mixture(("eye-irrit-2", 10.0), ("oxidane", 90.0)), substances)
    hazard = only(at, HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION)
    assert hazard is not None
    assert hazard.category == "2"
    assert hazard.h_code == "H319"


def test_unsuffixed_component_code_falls_back_to_the_category_code(
    water: SubstanceRecord,
) -> None:
    """A component code unrelated to the mixture-level code is not carried through."""
    odd = record(
        "repr-odd",
        classifications=[classification(HazardClass.REPRODUCTIVE_TOXICITY, "2", "H361d")],
    )
    result = classify_hazards(
        mixture(("repr-odd", 5.0), ("oxidane", 95.0)), {"repr-odd": odd, "oxidane": water}
    )
    hazard = only(result, HazardClass.REPRODUCTIVE_TOXICITY)
    assert hazard is not None
    assert hazard.h_code == "H361d"

    mismatched = record(
        "repr-mismatch",
        classifications=[classification(HazardClass.REPRODUCTIVE_TOXICITY, "2", "H319")],
    )
    result = classify_hazards(
        mixture(("repr-mismatch", 5.0), ("oxidane", 95.0)),
        {"repr-mismatch": mismatched, "oxidane": water},
    )
    hazard = only(result, HazardClass.REPRODUCTIVE_TOXICITY)
    assert hazard is not None
    assert hazard.h_code == "H361"


def test_plain_cat1_ingredients_give_no_subcategory(water: SubstanceRecord) -> None:
    """Ingredients classified Cat 1 with no letter cannot place the mixture in a sub-category."""
    plain = record(
        "skin-corr-1",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1", "H314")],
    )
    result = classify_hazards(
        mixture(("skin-corr-1", 5.0), ("oxidane", 95.0)),
        {"skin-corr-1": plain, "oxidane": water},
    )
    hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert hazard is not None
    assert hazard.category == "1"
    assert hazard.h_code == "H314"
    notes = [i.note for i in hazard.derivation.inputs if i.note]
    assert any("no sub-category is assigned" in note for note in notes)


def test_plain_cat1_does_not_dilute_a_real_subcategory(
    skin_corr_1a: SubstanceRecord, water: SubstanceRecord
) -> None:
    """1A ingredients reaching the threshold alone still give 1A when plain Cat 1 is present."""
    plain = record(
        "skin-corr-1",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1", "H314")],
    )
    result = classify_hazards(
        mixture(("skin-corr-1a", 5.0), ("skin-corr-1", 20.0), ("oxidane", 75.0)),
        {"skin-corr-1a": skin_corr_1a, "skin-corr-1": plain, "oxidane": water},
    )
    hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert hazard is not None
    assert hazard.category == "1A"


def test_plain_cat1_only_reaches_threshold_together(
    skin_corr_1a: SubstanceRecord, water: SubstanceRecord
) -> None:
    """When the letters alone fall short, the mixture is Cat 1 with no letter."""
    plain = record(
        "skin-corr-1",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1", "H314")],
    )
    result = classify_hazards(
        mixture(("skin-corr-1a", 2.0), ("skin-corr-1", 3.0), ("oxidane", 95.0)),
        {"skin-corr-1a": skin_corr_1a, "skin-corr-1": plain, "oxidane": water},
    )
    hazard = only(result, HazardClass.SKIN_CORROSION_IRRITATION)
    assert hazard is not None
    assert hazard.category == "1"


def test_lactation_h362_is_reported_not_evaluated(water: SubstanceRecord) -> None:
    """An H362 component produces a data gap, since the engine does not evaluate it."""
    substance = record(
        "lactation",
        classifications=[classification(HazardClass.REPRODUCTIVE_TOXICITY, "1A", "H362")],
    )
    result = classify_hazards(
        mixture(("lactation", 5.0), ("oxidane", 95.0)),
        {"lactation": substance, "oxidane": water},
    )
    gaps = [gap for gap in result.data_gaps if gap.field == "h362"]
    assert len(gaps) == 1
    assert gaps[0].impact == "H362 not evaluated by the rule engine"
    assert gaps[0].component == "lactation"


def test_no_lactation_gap_without_h362(
    reprotoxin_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """A reproductive toxin without H362 produces no lactation gap."""
    result = classify_hazards(
        mixture(("repr-1b", 5.0), ("oxidane", 95.0)),
        {"repr-1b": reprotoxin_1b, "oxidane": water},
    )
    assert not [gap for gap in result.data_gaps if gap.field == "h362"]


def test_scl_applies_to_stot_se_cat3(water: SubstanceRecord) -> None:
    """An SCL of 10% replaces the generic 20% Cat 3 additivity limit."""
    substance = record(
        "stot-se-3-scl",
        classifications=[classification(HazardClass.STOT_SINGLE_EXPOSURE, "3", "H335")],
        scls=[scl(HazardClass.STOT_SINGLE_EXPOSURE, "3", 10.0)],
    )
    substances = {"stot-se-3-scl": substance, "oxidane": water}

    below = classify_hazards(mixture(("stot-se-3-scl", 9.9), ("oxidane", 90.1)), substances)
    assert hazard_for(below, HazardClass.STOT_SINGLE_EXPOSURE) == []

    at = classify_hazards(mixture(("stot-se-3-scl", 10.0), ("oxidane", 90.0)), substances)
    hazards = hazard_for(at, HazardClass.STOT_SINGLE_EXPOSURE)
    assert [h.h_code for h in hazards] == ["H335"]
    assert pytest.approx(hazards[0].derivation.margin_pct, abs=1e-9) == 0.0
    assert "10%/10%" in hazards[0].derivation.computation
