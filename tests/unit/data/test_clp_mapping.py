"""Notation mapping and Annex VI limit-column parsing."""

import pytest

from sds_agent.data.clp_mapping import (
    ANNEX_VI_ABBREVIATIONS,
    UnknownNotationError,
    map_annex_vi_code,
    map_h_code,
    normalise_category,
    parse_ates,
    parse_concentration_band,
    parse_m_factors,
    to_number,
)
from sds_agent.models import HazardClass


@pytest.mark.parametrize(
    ("code", "h_code", "hazard_class", "category"),
    [
        ("Skin Corr. 1B", "H314", HazardClass.SKIN_CORROSION_IRRITATION, "1B"),
        ("Skin Irrit. 2", "H315", HazardClass.SKIN_CORROSION_IRRITATION, "2"),
        ("Eye Dam. 1", "H318", HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "1"),
        ("Eye Irrit. 2", "H319", HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "2"),
        ("Acute Tox. 3", "H301", HazardClass.ACUTE_TOXICITY_ORAL, "3"),
        ("Acute Tox. 4", "H312", HazardClass.ACUTE_TOXICITY_DERMAL, "4"),
        ("Acute Tox. 2", "H330", HazardClass.ACUTE_TOXICITY_INHALATION, "2"),
        ("STOT SE 3", "H335", HazardClass.STOT_SINGLE_EXPOSURE, "3"),
        ("STOT RE 2", "H373", HazardClass.STOT_REPEATED_EXPOSURE, "2"),
        ("Aquatic Chronic 1", "H410", HazardClass.AQUATIC_CHRONIC, "1"),
        ("Aquatic Acute 1", "H400", HazardClass.AQUATIC_ACUTE, "1"),
        ("Flam. Liq. 2", "H225", HazardClass.FLAMMABLE_LIQUID, "2"),
        ("Ox. Liq. 1", "H271", HazardClass.OXIDISING_LIQUID, "1"),
        ("Met. Corr. 1", "H290", HazardClass.CORROSIVE_TO_METALS, "1"),
        ("Resp. Sens. 1", "H334", HazardClass.RESPIRATORY_SENSITISATION, "1"),
        ("Skin Sens. 1A", "H317", HazardClass.SKIN_SENSITISATION, "1A"),
        ("Carc. 1B", "H350", HazardClass.CARCINOGENICITY, "1B"),
        ("Muta. 2", "H341", HazardClass.GERM_CELL_MUTAGENICITY, "2"),
        ("Repr. 1B", "H360FD", HazardClass.REPRODUCTIVE_TOXICITY, "1B"),
        ("Asp. Tox. 1", "H304", HazardClass.ASPIRATION_HAZARD, "1"),
    ],
)
def test_annex_vi_codes_map(
    code: str, h_code: str, hazard_class: HazardClass, category: str
) -> None:
    """Every Annex VI abbreviation this project handles maps to a class and category."""
    mapped = map_annex_vi_code(code, h_code)
    assert mapped is not None
    assert mapped.hazard_class is hazard_class
    assert mapped.category == category


def test_every_declared_abbreviation_is_mappable() -> None:
    """Nothing in the abbreviation table is unreachable."""
    for abbreviation in ANNEX_VI_ABBREVIATIONS:
        mapped = map_annex_vi_code(f"{abbreviation} 1")
        assert mapped is not None


def test_out_of_scope_abbreviation_returns_none() -> None:
    """A known but out-of-scope class is skipped, not an error."""
    assert map_annex_vi_code("Lact.", "H362") is None
    assert map_annex_vi_code("Press. Gas 1", "H280") is None


def test_unknown_abbreviation_raises() -> None:
    """Unrecognised notation fails loudly so a build cannot drop a classification."""
    with pytest.raises(UnknownNotationError, match="unknown Annex VI abbreviation"):
        map_annex_vi_code("Spooky Haz. 2", "H999")


def test_acute_toxicity_needs_its_h_code() -> None:
    """Acute Tox. alone does not say which route applies."""
    with pytest.raises(UnknownNotationError, match="exposure route"):
        map_annex_vi_code("Acute Tox. 3")


def test_h_code_mapping_uses_the_dataset() -> None:
    """H-codes map through ghs_codes.json, including suffixed forms."""
    mapped = map_h_code("H360FD")
    assert mapped is not None
    assert mapped.hazard_class is HazardClass.REPRODUCTIVE_TOXICITY
    assert mapped.h_code == "H360FD"


def test_multi_category_h_code_uses_plain_category_with_a_note() -> None:
    """H314 covers 1/1A/1B/1C, so it is recorded as Cat 1 with an explanation."""
    mapped = map_h_code("H314")
    assert mapped is not None
    assert mapped.category == "1"
    assert mapped.note is not None
    assert "several categories" in mapped.note


def test_h_code_outside_our_scope_returns_none() -> None:
    """A code for a class this engine does not classify is skipped."""
    assert map_h_code("H280") is None


def test_unknown_h_code_raises() -> None:
    """A code absent from the dataset is an error, not a silent skip."""
    with pytest.raises(UnknownNotationError, match="not in ghs_codes.json"):
        map_h_code("H998")


@pytest.mark.parametrize(
    ("raw", "category"),
    [
        ("Category 2", "2"),
        ("Category 2A", "2A"),
        ("Category 1, 1A, 1B, 1C", "1"),
        ("Category 1, 1A, 1B", "1"),
    ],
)
def test_category_normalisation(raw: str, category: str) -> None:
    """Dataset category strings reduce to one label."""
    assert normalise_category(raw)[0] == category


@pytest.mark.parametrize(
    ("text", "lower", "upper"),
    [
        ("C ≥ 25 %", 25.0, None),
        ("C >= 25 %", 25.0, None),
        ("10 % ≤ C < 25 %", 10.0, 25.0),
        ("0,1 % ≤ C < 1 %", 0.1, 1.0),
        ("C ≥ 0,2 %", 0.2, None),
        ("C < 1 %", None, 1.0),
        ("C ≥ 5 %", 5.0, None),
    ],
)
def test_concentration_bands_parse(text: str, lower: float | None, upper: float | None) -> None:
    """Both comparison styles and comma decimals are read correctly."""
    band = parse_concentration_band(text)
    assert band is not None
    assert band.lower_pct == lower
    assert band.upper_pct == upper
    assert band.raw_text == text


def test_text_without_a_band_parses_to_none() -> None:
    """A limits cell with no band gives None rather than a wrong number."""
    assert parse_concentration_band("M = 10") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1,5", 1.5), ("25", 25.0), ("0,05", 0.05)],
)
def test_comma_decimals(raw: str, expected: float) -> None:
    """Annex VI writes decimals with commas."""
    assert to_number(raw) == expected


def test_m_factors_parse_per_kind() -> None:
    """Acute and chronic M-factors are kept apart."""
    assert parse_m_factors("M = 10") == {"acute": 10, "chronic": 10}
    assert parse_m_factors("Aquatic Acute 1: M = 100; Aquatic Chronic 1: M = 10") == {
        "acute": 100,
        "chronic": 10,
    }
    assert parse_m_factors("C >= 25 %") == {}


def test_ates_parse_with_routes() -> None:
    """ATE entries carry their route, value and unit."""
    assert parse_ates("ATE (oral) = 500 mg/kg bw")[0]["route"] == "oral"
    assert parse_ates("ATE (inhalation: vapour) = 3 mg/l")[0]["route"] == "inhalation_vapour"
    assert parse_ates("ATE (inhalation: dust/mist) = 0,5 mg/l")[0]["value"] == 0.5
    assert parse_ates("no estimates here") == []


def test_unknown_ate_route_raises() -> None:
    """An unrecognised route fails loudly rather than being dropped."""
    with pytest.raises(UnknownNotationError, match="unknown ATE route"):
        parse_ates("ATE (intravenous) = 5 mg/kg")
