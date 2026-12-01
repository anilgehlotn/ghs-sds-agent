"""The substance service: source priority, water, and the snapshot."""

from pathlib import Path

import pytest
import yaml

from sds_agent.data.curated import build_from_curated, load_curated
from sds_agent.data.pubchem import parse_ghs_classification
from sds_agent.data.service import get_substance
from sds_agent.data.snapshot import SnapshotError, get_snapshot_record, load_snapshot
from sds_agent.models import HazardClass, SubstanceRecord
from tests.unit.data.conftest import FakeHttpClient, load_fixture

REPO_ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = REPO_ROOT / "data" / "snapshots" / "substances.json"

CURATED_FIXTURE = {
    "substances": {
        "7647-01-0": {
            "index_number": "017-002-01-X",
            "name": "hydrogen chloride",
            "classifications": [
                {"abbreviation": "Skin Corr.", "category": "1B", "h_code": "H314"},
                {"abbreviation": "STOT SE", "category": "3", "h_code": "H335"},
            ],
            "scls": [
                {
                    "abbreviation": "Skin Corr.",
                    "category": "1B",
                    "h_code": "H314",
                    "lower_pct": 25.0,
                    "upper_pct": None,
                    "raw_text": "Skin Corr. 1B; H314: C >= 25 %",
                },
                {
                    "abbreviation": "Skin Irrit.",
                    "category": "2",
                    "h_code": "H315",
                    "lower_pct": 10.0,
                    "upper_pct": 25.0,
                    "raw_text": "Skin Irrit. 2; H315: 10 % <= C < 25 %",
                },
            ],
            "m_factors": {},
            "ates": [{"route": "oral", "value": 500.0, "unit": "mg/kg"}],
            "notes": "",
            "source": {
                "version": "TEST FIXTURE, not real Annex VI data",
                "url": "https://example.invalid/annex-vi",
                "retrieved_date": "2026-12-02",
            },
        }
    }
}
"""A stand-in curated entry. The numbers are shaped like Annex VI but are a test fixture."""


@pytest.fixture
def curated_file(tmp_path: Path) -> Path:
    """A curated file on disk for the priority tests."""
    path = tmp_path / "substances.yaml"
    path.write_text(yaml.safe_dump(CURATED_FIXTURE), encoding="utf-8")
    load_curated.cache_clear()
    return path


def test_curated_data_takes_priority_over_pubchem(
    fake_client: FakeHttpClient, curated_file: Path
) -> None:
    """With a curated Annex VI entry, PubChem's classification is not used."""
    record = get_substance("chlorane", fake_client, curated_path=curated_file)
    assert record.resolved is True
    assert record.cas == "7647-01-0"
    assert {c.source.source_type for c in record.classifications} == {"clp_annex_vi"}
    assert all("PubChem PUG-View" not in c.source.reference for c in record.classifications)
    assert [c.h_code for c in record.classifications] == ["H314", "H335"]
    assert len(record.specific_concentration_limits) == 2
    assert record.specific_concentration_limits[0].lower_pct == 25.0
    assert record.acute_toxicity_estimates[0].value == 500.0


def test_pubchem_used_when_not_curated(fake_client: FakeHttpClient, tmp_path: Path) -> None:
    """Without a curated entry, PubChem supplies the classifications and a limits gap."""
    load_curated.cache_clear()
    record = get_substance("chlorane", fake_client, curated_path=tmp_path / "missing.yaml")
    assert record.classifications
    assert all("PubChem PUG-View" in c.source.reference for c in record.classifications)
    assert record.specific_concentration_limits == []
    assert any(gap.field == "specific_concentration_limits" for gap in record.data_gaps)


def test_water_has_no_classifications_and_no_data_gap(
    fake_client: FakeHttpClient, tmp_path: Path
) -> None:
    """Water is known not classified, which is different from unknown."""
    load_curated.cache_clear()
    record = get_substance("oxidane", fake_client, curated_path=tmp_path / "missing.yaml")
    assert record.resolved is True
    assert record.classifications == []
    assert record.data_gaps == []


def test_unresolved_substance_carries_only_a_gap(
    fake_client: FakeHttpClient, tmp_path: Path
) -> None:
    """An unknown name produces an unresolved record with a gap and no hazard data."""
    load_curated.cache_clear()
    record = get_substance("notarealchemicalxyz", fake_client, curated_path=tmp_path / "x.yaml")
    assert record.resolved is False
    assert record.classifications == []
    assert len(record.data_gaps) == 1


def test_curated_minimum_classification_adds_a_gap() -> None:
    """An Annex VI minimum classification (*) is kept, with a gap explaining it."""
    entry = dict(CURATED_FIXTURE["substances"]["7647-01-0"])
    entry["classifications"] = [
        {"abbreviation": "Acute Tox.", "category": "4", "h_code": "H302", "notes": "*"}
    ]
    classifications, _, _, _, gaps, _ = build_from_curated(entry, "test substance")
    assert classifications[0].hazard_class is HazardClass.ACUTE_TOXICITY_ORAL
    assert len(gaps) == 1
    assert "minimum classification" in gaps[0].impact


def test_pubchem_parser_prefers_the_harmonised_entry() -> None:
    """The CLP harmonised entry wins over the notification summary."""
    parsed = parse_ghs_classification(load_fixture("pugview_ghs_313.json"))
    assert parsed.source_used == "clp_harmonised"
    assert {c.source.source_type for c in parsed.classifications} == {"clp_annex_vi"}
    assert "H314" in {c.h_code for c in parsed.classifications}


def test_pubchem_parser_reports_water_as_not_classified() -> None:
    """Water's record says it does not meet the criteria, and yields nothing."""
    parsed = parse_ghs_classification(load_fixture("pugview_ghs_962.json"))
    assert parsed.classifications == []
    assert parsed.explicitly_not_classified is True


# --------------------------------------------------------------------------------------
# Snapshot
# --------------------------------------------------------------------------------------


def test_snapshot_records_all_validate() -> None:
    """Every record in the committed snapshot is a valid SubstanceRecord."""
    records = load_snapshot(SNAPSHOT)
    assert len(records) >= 12
    for record in records.values():
        assert isinstance(record, SubstanceRecord)


def test_every_snapshot_classification_has_a_source() -> None:
    """No classification may exist without provenance."""
    for record in load_snapshot(SNAPSHOT).values():
        for classification in record.classifications:
            assert classification.source.reference.strip()
            assert classification.source.source_type in {
                "clp_annex_vi",
                "pubchem",
                "curated",
            }
        for limit in record.specific_concentration_limits:
            assert limit.source.reference.strip()
        for m_factor in record.m_factors:
            assert m_factor.source.reference.strip()
        for estimate in record.acute_toxicity_estimates:
            assert estimate.source.reference.strip()


def test_snapshot_covers_every_evaluation_component() -> None:
    """Every component named by the evaluation mixtures is in the snapshot."""
    import yaml as yaml_module

    wanted: set[str] = set()
    for path in sorted((REPO_ROOT / "eval" / "mixtures").glob("*.yaml")):
        data = yaml_module.safe_load(path.read_text(encoding="utf-8")) or {}
        for component in data.get("components") or []:
            wanted.add(str(component["iupac_name"]).strip().casefold())
    assert wanted <= set(load_snapshot(SNAPSHOT))


def test_snapshot_lookup_is_case_insensitive() -> None:
    """Names match however they are cased."""
    assert get_snapshot_record("Ethanol", SNAPSHOT) is not None
    assert get_snapshot_record("ETHANOL", SNAPSHOT) is not None
    assert get_snapshot_record("not in the snapshot", SNAPSHOT) is None


def test_missing_snapshot_raises_with_instructions(tmp_path: Path) -> None:
    """A missing snapshot says how to build it."""
    with pytest.raises(SnapshotError, match="build_substance_snapshot"):
        load_snapshot(tmp_path / "nope.json")


# --------------------------------------------------------------------------------------
# The snapshot now carries curated Annex VI data. These lock that in, so a regression to
# the earlier PubChem-only snapshot (which had no SCLs, M-factors or ATEs) fails here.
# --------------------------------------------------------------------------------------


def test_snapshot_uses_curated_annex_vi_data() -> None:
    """Every classified substance is sourced to Annex VI, not to PubChem."""
    records = load_snapshot(SNAPSHOT)
    classified = [r for r in records.values() if r.classifications]
    assert classified
    for record in classified:
        for classification in record.classifications:
            assert classification.source.source_type == "clp_annex_vi"
            assert "EU CLP Annex VI" in classification.source.reference
            assert "ATP 23" in classification.source.reference


def test_snapshot_has_hydrochloric_acid_scls() -> None:
    """The aqueous HCl entry's four SCLs are present, which the gas entry does not have."""
    record = get_snapshot_record("chlorane", SNAPSHOT)
    assert record is not None
    assert "017-002-01-X" in record.classifications[0].source.reference
    bands = sorted(
        (limit.hazard_class.value, limit.category, limit.lower_pct, limit.upper_pct)
        for limit in record.specific_concentration_limits
    )
    assert bands == [
        ("serious_eye_damage_irritation", "2", 10.0, 25.0),
        ("skin_corrosion_irritation", "1B", 25.0, None),
        ("skin_corrosion_irritation", "2", 10.0, 25.0),
        ("stot_single_exposure", "3", 10.0, None),
    ]


def test_snapshot_has_sodium_hypochlorite_m_factors() -> None:
    """Acute M = 10 and chronic M = 1, in that order."""
    record = get_snapshot_record("sodium hypochlorite", SNAPSHOT)
    assert record is not None
    factors = {m.hazard_class.value: m.value for m in record.m_factors}
    assert factors == {"aquatic_acute": 10, "aquatic_chronic": 1}


def test_snapshot_has_formaldehyde_ates() -> None:
    """Formaldehyde is the one evaluation substance with Annex VI ATEs."""
    record = get_snapshot_record("formaldehyde", SNAPSHOT)
    assert record is not None
    estimates = {e.route: (e.value, e.unit) for e in record.acute_toxicity_estimates}
    assert estimates == {
        "inhalation_gas": (100.0, "ppmV"),
        "oral": (500.0, "mg/kg"),
    }
    assert all(not e.is_converted_from_category for e in record.acute_toxicity_estimates)


def test_snapshot_minimum_classifications_are_flagged() -> None:
    """Annex VI single-asterisk entries carry a data gap, not a silent acceptance."""
    record = get_snapshot_record("methanol", SNAPSHOT)
    assert record is not None
    gaps = [gap for gap in record.data_gaps if "minimum classification" in gap.impact]
    assert len(gaps) == 3  # the three Acute Tox. 3 * entries


def test_water_remains_unclassified_in_the_snapshot() -> None:
    """Water has no Annex VI entry and stays known-not-classified with no gaps."""
    record = get_snapshot_record("oxidane", SNAPSHOT)
    assert record is not None
    assert record.resolved is True
    assert record.classifications == []
    assert record.data_gaps == []
