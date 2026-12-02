"""Engine-level behaviour: data gaps, derivations and the rule pack."""

from sds_agent.models import Component, HazardClass, SubstanceRecord
from sds_agent.rule_engine import RULE_PACK, classify_hazards
from sds_agent.rule_engine.engine import hazards_by_class
from tests.unit.rule_engine.conftest import classification, mixture, record


def test_rule_pack_is_recorded(water: SubstanceRecord) -> None:
    """Every result names the rule pack it was produced with."""
    result = classify_hazards(mixture(("oxidane", 100.0)), {"oxidane": water})
    assert result.rule_pack == RULE_PACK == "un-ghs-rev11-clp-aligned"


def test_water_only_mixture_is_clean(water: SubstanceRecord) -> None:
    """A resolved, unclassified substance produces neither hazards nor gaps."""
    result = classify_hazards(mixture(("oxidane", 100.0)), {"oxidane": water})
    assert result.hazards == []
    assert result.data_gaps == []


def test_unresolved_substance_creates_a_gap(
    unresolved: SubstanceRecord, water: SubstanceRecord
) -> None:
    """An unresolved substance is reported, not guessed at."""
    result = classify_hazards(
        mixture(("unobtainium", 5.0), ("oxidane", 95.0)),
        {"unobtainium": unresolved, "oxidane": water},
    )
    gaps = [gap for gap in result.data_gaps if gap.field == "resolved"]
    assert len(gaps) == 1
    assert gaps[0].component == "unobtainium"


def test_missing_substance_record_creates_a_gap(water: SubstanceRecord) -> None:
    """A component with no record at all is reported too."""
    result = classify_hazards(mixture(("mystery", 5.0), ("oxidane", 95.0)), {"oxidane": water})
    assert any(gap.field == "substance_record" for gap in result.data_gaps)


def test_missing_concentration_creates_a_gap(
    skin_corr_1b: SubstanceRecord, water: SubstanceRecord
) -> None:
    """A component without a concentration is excluded from the rules and reported."""
    components = [
        Component(iupac_name="skin-corr-1b", concentration_pct=None),
        Component(iupac_name="oxidane", concentration_pct=90.0),
    ]
    result = classify_hazards(components, {"skin-corr-1b": skin_corr_1b, "oxidane": water})
    assert result.hazards == []
    gaps = [gap for gap in result.data_gaps if gap.field == "concentration_pct"]
    assert len(gaps) == 1
    assert gaps[0].component == "skin-corr-1b"


def test_substance_lookup_is_case_insensitive(skin_corr_1b: SubstanceRecord) -> None:
    """Component names match their records regardless of case."""
    result = classify_hazards(mixture(("Skin-Corr-1B", 10.0)), {"skin-corr-1b": skin_corr_1b})
    assert any(h.hazard_class == HazardClass.SKIN_CORROSION_IRRITATION for h in result.hazards)


def test_display_name_is_used_in_derivations(skin_corr_1b: SubstanceRecord) -> None:
    """A component's display name is what appears in the audit trail."""
    components = [
        Component(iupac_name="skin-corr-1b", concentration_pct=10.0, display_name="caustic X")
    ]
    result = classify_hazards(components, {"skin-corr-1b": skin_corr_1b})
    assert result.hazards[0].derivation.inputs[0].component == "caustic X"


def test_every_hazard_has_a_complete_derivation(
    hydrogen_chloride: SubstanceRecord,
    carcinogen_1b: SubstanceRecord,
    aquatic_acute_1_m10: SubstanceRecord,
    water: SubstanceRecord,
) -> None:
    """No hazard may be returned without a citation and a computation."""
    substances = {
        "chlorane": hydrogen_chloride,
        "carc-1b": carcinogen_1b,
        "aquatic-1-m10": aquatic_acute_1_m10,
        "oxidane": water,
    }
    result = classify_hazards(
        mixture(("chlorane", 30.0), ("carc-1b", 5.0), ("aquatic-1-m10", 5.0), ("oxidane", 60.0)),
        substances,
    )
    assert result.hazards
    for hazard in result.hazards:
        assert hazard.derivation.rule_id
        assert hazard.derivation.computation.strip()
        assert hazard.derivation.citation.strip()
        assert hazard.derivation.margin_unit, "a margin with no unit cannot be read (#41)"
        assert hazard.confidence in {"high", "medium", "low"}


def test_only_the_most_severe_category_per_class(water: SubstanceRecord) -> None:
    """A substance classified in two categories of one class yields one mixture hazard."""
    substance = record(
        "both",
        classifications=[
            classification(HazardClass.CARCINOGENICITY, "1B", "H350"),
            classification(HazardClass.CARCINOGENICITY, "2", "H351"),
        ],
    )
    result = classify_hazards(
        mixture(("both", 5.0), ("oxidane", 95.0)), {"both": substance, "oxidane": water}
    )
    grouped = hazards_by_class(result)
    assert [h.h_code for h in grouped[HazardClass.CARCINOGENICITY]] == ["H350"]


def test_result_round_trips_through_json(
    hydrogen_chloride: SubstanceRecord, water: SubstanceRecord
) -> None:
    """The result is a plain Pydantic model and survives serialisation."""
    from sds_agent.rule_engine.engine import ClassificationResult

    result = classify_hazards(
        mixture(("chlorane", 30.0), ("oxidane", 70.0)),
        {"chlorane": hydrogen_chloride, "oxidane": water},
    )
    restored = ClassificationResult.model_validate_json(result.model_dump_json())
    assert restored == result
