"""SCL bands for classes the substance is not classified for.

An Annex VI specific concentration limit can name a hazard class the substance itself does not
carry: formaldehyde has no STOT SE 3 classification, but its limits column reads
``STOT SE 3; H335: C >= 5.0%``, which is a statement about mixtures. These tests cover that
band acting as a classification, and check that bands on classes the substance *is* classified
for keep behaving exactly as before.
"""

import pytest

from sds_agent.models import HazardClass, SubstanceRecord
from sds_agent.rule_engine import classify_hazards
from sds_agent.rule_engine.rules import SCL_BAND_NOTE, scl_band_h_code
from tests.unit.rule_engine.conftest import classification, mixture, record, scl

BAND_NOTE = "classified via Annex VI SCL band (substance not classified for this class)"


def hazards_for(result, hazard_class: HazardClass) -> list:
    """Every hazard returned for one class."""
    return [h for h in result.hazards if h.hazard_class == hazard_class]


def notes_of(hazard) -> list[str]:
    """Every note on a hazard's derivation inputs."""
    return [item.note or "" for item in hazard.derivation.inputs]


@pytest.fixture
def stot_band_only() -> SubstanceRecord:
    """A substance with a STOT SE 3 band and no STOT classification, like formaldehyde."""
    return record(
        "band-only",
        classifications=[classification(HazardClass.CARCINOGENICITY, "1B", "H350")],
        scls=[scl(HazardClass.STOT_SINGLE_EXPOSURE, "3", 5.0)],
    )


def test_note_constant_matches_the_specification() -> None:
    """The note text is fixed, so a reviewer can grep for it."""
    assert SCL_BAND_NOTE == BAND_NOTE


@pytest.mark.parametrize(
    ("concentration", "classified"),
    [(4.99, False), (5.0, True)],
)
def test_band_classifies_at_its_lower_bound(
    stot_band_only: SubstanceRecord,
    water: SubstanceRecord,
    concentration: float,
    classified: bool,
) -> None:
    """The band's lower bound is the threshold: 4.99% gives nothing, 5.0% gives H335."""
    result = classify_hazards(
        mixture(("band-only", concentration), ("oxidane", 100 - concentration)),
        {"band-only": stot_band_only, "oxidane": water},
    )
    hazards = hazards_for(result, HazardClass.STOT_SINGLE_EXPOSURE)
    assert bool(hazards) is classified
    if hazards:
        assert hazards[0].h_code == "H335"
        assert hazards[0].category == "3"


def test_band_result_carries_zero_margin_and_the_note(
    stot_band_only: SubstanceRecord, water: SubstanceRecord
) -> None:
    """At exactly the band's bound the margin is zero, and the derivation explains the basis."""
    result = classify_hazards(
        mixture(("band-only", 5.0), ("oxidane", 95.0)),
        {"band-only": stot_band_only, "oxidane": water},
    )
    hazard = hazards_for(result, HazardClass.STOT_SINGLE_EXPOSURE)[0]
    assert pytest.approx(hazard.derivation.margin_pct, abs=1e-9) == 0.0
    assert any(BAND_NOTE in note for note in notes_of(hazard))
    assert any("limit 5% from the substance SCL band" in note for note in notes_of(hazard))
    assert "5%/5%" in hazard.derivation.computation


def test_band_does_not_fire_for_the_other_cat3_effect(
    stot_band_only: SubstanceRecord, water: SubstanceRecord
) -> None:
    """A Cat 3 band implies H335, never H336."""
    result = classify_hazards(
        mixture(("band-only", 50.0), ("oxidane", 50.0)),
        {"band-only": stot_band_only, "oxidane": water},
    )
    codes = {h.h_code for h in hazards_for(result, HazardClass.STOT_SINGLE_EXPOSURE)}
    assert codes == {"H335"}


def test_band_is_ignored_for_a_class_the_substance_is_classified_for(
    water: SubstanceRecord,
) -> None:
    """A band on a class the substance carries stays a limit override, not a classification.

    The substance is Skin Corr. 1B with a Cat 2 band at 10%. At 10% it must reach mixture
    Cat 2 through the existing 10x weighting path, with the ordinary SCL note and no band note.
    """
    substance = record(
        "classified-too",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314")],
        scls=[
            scl(HazardClass.SKIN_CORROSION_IRRITATION, "1B", 25.0),
            scl(HazardClass.SKIN_CORROSION_IRRITATION, "2", 10.0),
        ],
    )
    result = classify_hazards(
        mixture(("classified-too", 10.0), ("oxidane", 90.0)),
        {"classified-too": substance, "oxidane": water},
    )
    hazard = hazards_for(result, HazardClass.SKIN_CORROSION_IRRITATION)[0]
    assert hazard.category == "2"
    assert any("from the substance SCL" in note for note in notes_of(hazard))
    assert not any(BAND_NOTE in note for note in notes_of(hazard))


@pytest.fixture
def formaldehyde_like() -> SubstanceRecord:
    """Formaldehyde's real Annex VI shape: Skin Corr. 1B plus banded irritation limits."""
    return record(
        "formaldehyde-like",
        classifications=[
            classification(HazardClass.CARCINOGENICITY, "1B", "H350"),
            classification(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314"),
        ],
        scls=[
            scl(HazardClass.STOT_SINGLE_EXPOSURE, "3", 5.0),
            scl(HazardClass.SKIN_CORROSION_IRRITATION, "1B", 25.0),
            scl(HazardClass.SKIN_CORROSION_IRRITATION, "2", 5.0),
            scl(HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "2", 5.0),
        ],
    )


def test_ten_percent_formaldehyde_is_irritant_not_corrosive(
    formaldehyde_like: SubstanceRecord, water: SubstanceRecord
) -> None:
    """At 10% the Skin Irrit. 2 and Eye Irrit. 2 bands give H315 and H319, not H314."""
    result = classify_hazards(
        mixture(("formaldehyde-like", 10.0), ("oxidane", 90.0)),
        {"formaldehyde-like": formaldehyde_like, "oxidane": water},
    )
    codes = {h.h_code for h in result.hazards}
    assert "H315" in codes
    assert "H319" in codes
    assert "H314" not in codes
    assert "H318" not in codes


def test_ten_percent_formaldehyde_also_gets_h335(
    formaldehyde_like: SubstanceRecord, water: SubstanceRecord
) -> None:
    """The STOT SE 3 band fires at 10% too, since it needs only 5%."""
    result = classify_hazards(
        mixture(("formaldehyde-like", 10.0), ("oxidane", 90.0)),
        {"formaldehyde-like": formaldehyde_like, "oxidane": water},
    )
    hazards = hazards_for(result, HazardClass.STOT_SINGLE_EXPOSURE)
    assert [h.h_code for h in hazards] == ["H335"]
    assert any(BAND_NOTE in note for note in notes_of(hazards[0]))


def test_band_works_for_a_cut_off_class(water: SubstanceRecord) -> None:
    """The fallback is general: a carcinogenicity band classifies at its own bound."""
    substance = record(
        "carc-band",
        classifications=[classification(HazardClass.SKIN_SENSITISATION, "1", "H317")],
        scls=[scl(HazardClass.CARCINOGENICITY, "1B", 0.5)],
    )
    substances = {"carc-band": substance, "oxidane": water}
    below = classify_hazards(mixture(("carc-band", 0.4), ("oxidane", 99.6)), substances)
    at = classify_hazards(mixture(("carc-band", 0.5), ("oxidane", 99.5)), substances)
    assert hazards_for(below, HazardClass.CARCINOGENICITY) == []
    hazard = hazards_for(at, HazardClass.CARCINOGENICITY)[0]
    assert hazard.h_code == "H350"
    assert hazard.category == "1B"
    assert any(BAND_NOTE in note for note in notes_of(hazard))


def test_band_for_a_class_outside_the_engine_is_ignored(water: SubstanceRecord) -> None:
    """A band on a class this engine does not classify produces nothing."""
    substance = record(
        "ox-band",
        classifications=[classification(HazardClass.SKIN_SENSITISATION, "1", "H317")],
        scls=[scl(HazardClass.ACUTE_TOXICITY_ORAL, "4", 1.0)],
    )
    result = classify_hazards(
        mixture(("ox-band", 50.0), ("oxidane", 50.0)),
        {"ox-band": substance, "oxidane": water},
    )
    assert hazards_for(result, HazardClass.ACUTE_TOXICITY_ORAL) == []


@pytest.mark.parametrize(
    ("hazard_class", "category", "h_code"),
    [
        (HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314"),
        (HazardClass.SKIN_CORROSION_IRRITATION, "2", "H315"),
        (HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "1", "H318"),
        (HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "2", "H319"),
        (HazardClass.STOT_SINGLE_EXPOSURE, "3", "H335"),
        (HazardClass.STOT_REPEATED_EXPOSURE, "2", "H373"),
        (HazardClass.AQUATIC_CHRONIC, "2", "H411"),
        (HazardClass.CARCINOGENICITY, "2", "H351"),
    ],
)
def test_band_h_code_lookup(hazard_class: HazardClass, category: str, h_code: str) -> None:
    """The band-to-H-code map covers the classes bands appear on."""
    assert scl_band_h_code(hazard_class, category) == h_code


def test_band_h_code_lookup_declines_acute_toxicity() -> None:
    """Acute toxicity is decided by the ATE formula, not by a concentration band."""
    assert scl_band_h_code(HazardClass.ACUTE_TOXICITY_ORAL, "3") is None
