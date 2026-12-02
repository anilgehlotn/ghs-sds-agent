"""Classify every evaluation mixture from the committed snapshot. No network.

This is the end-to-end path the evaluation will use: snapshot -> rule engine -> label.
"""

from pathlib import Path

import pytest

from sds_agent.data.snapshot import load_snapshot
from sds_agent.evaluation import load_mixture
from sds_agent.models import MixtureClassification, SubstanceRecord
from sds_agent.rule_engine import classify_hazards
from sds_agent.rule_engine.label import build_mixture_classification

REPO_ROOT = Path(__file__).resolve().parents[2]
MIXTURE_FILES = sorted((REPO_ROOT / "eval" / "mixtures").glob("*.yaml"))
SNAPSHOT = REPO_ROOT / "data" / "snapshots" / "substances.json"


def classify(path: Path) -> tuple[MixtureClassification, list[str]]:
    """Run one mixture file through the whole offline pipeline."""
    mixture = load_mixture(path)
    snapshot = load_snapshot(SNAPSHOT)
    substances: dict[str, SubstanceRecord] = {
        component.iupac_name: record
        for component in mixture.components
        if (record := snapshot.get(component.iupac_name.strip().casefold())) is not None
    }
    result = classify_hazards(mixture.components, substances)
    return build_mixture_classification(result)


@pytest.mark.parametrize("path", MIXTURE_FILES, ids=lambda p: p.stem)
def test_every_mixture_classifies(path: Path) -> None:
    """Each mixture produces a valid classification with sourced derivations."""
    classification, _notes = classify(path)
    assert isinstance(classification, MixtureClassification)
    assert classification.rule_pack == "un-ghs-rev11-clp-aligned"
    for hazard in classification.hazards:
        assert hazard.derivation.computation.strip()
        assert hazard.derivation.citation.strip()
        # #41: the margin is unreadable without its unit, so no hazard may ship without one.
        assert hazard.derivation.margin_unit in {
            "percent_of_threshold",
            "percentage_points",
            "percent_of_estimate",
            "not_applicable",
        }, hazard.derivation.margin_unit
        assert (hazard.derivation.margin_pct is None) == (
            hazard.derivation.margin_unit == "not_applicable"
        )
    for statement in classification.label.hazard_statements:
        assert statement.text.strip()
    restored = MixtureClassification.model_validate_json(classification.model_dump_json())
    assert restored == classification


def test_summary_table(capsys: pytest.CaptureFixture[str]) -> None:
    """Print the summary table for all six mixtures."""
    rows: list[str] = []
    header = f"{'mixture':28} {'H-codes':34} {'pictograms':16} {'signal':8} {'gaps':>4}"
    rows.append(header)
    rows.append("-" * len(header))
    for path in MIXTURE_FILES:
        classification, _ = classify(path)
        codes = ",".join(s.code for s in classification.label.hazard_statements) or "-"
        pictograms = ",".join(classification.label.pictograms) or "-"
        rows.append(
            f"{path.stem:28} {codes:34} {pictograms:16} "
            f"{classification.label.signal_word or '-':8} {len(classification.data_gaps):>4}"
        )

    assert len(rows) == len(MIXTURE_FILES) + 2
    with capsys.disabled():
        print("\n--- evaluation mixtures, classified offline from the snapshot ---")
        print("\n".join(rows))


# The engine's current output for each mixture, once the curated Annex VI specific
# concentration limits, M-factors and ATEs are in the snapshot. These are NOT ground truth:
# the comparison against supplier SDSs happens in #16. They are here so that losing the
# Annex VI data, or mis-pairing an M-factor, fails a test instead of passing quietly.
EXPECTED_OUTPUT: dict[str, tuple[list[str], list[str], str | None]] = {
    "m1_ethanol_70": (["H225"], ["GHS02"], "Danger"),
    # Xylene (CAS 1330-20-7) is 93.79% of this mixture and is classified Flam. Liq. 3,
    # Acute Tox. 4 (H332/H312) and Skin Irrit. 2. H304 and H373 are gone because ethylbenzene
    # fell from 20% to 6%, below the 10% generic limit for aspiration and STOT RE.
    "m2_xylenes": (
        ["H225", "H312", "H315", "H332"],
        ["GHS02", "GHS07"],
        "Danger",
    ),
    "m3_hydrochloric_acid_10": (["H315", "H319", "H335"], ["GHS07"], "Warning"),
    "m4_sodium_hypochlorite_5": (["H314", "H400", "H411"], ["GHS05", "GHS09"], "Danger"),
    "m5_formalin_37": (
        # H335 comes from formaldehyde's Annex VI SCL band (STOT SE 3; H335: C >= 5.0%),
        # which the substance itself is not classified for.
        ["H225", "H302", "H314", "H317", "H330", "H335", "H341", "H350", "H370"],
        ["GHS02", "GHS05", "GHS06", "GHS08"],
        "Danger",
    ),
    "m6_hydrogen_peroxide_30": (["H302", "H318"], ["GHS05", "GHS07"], "Danger"),
}


@pytest.mark.parametrize("path", MIXTURE_FILES, ids=lambda p: p.stem)
def test_output_matches_the_recorded_engine_result(path: Path) -> None:
    """Each mixture still produces the result the curated Annex VI data gives."""
    classification, _ = classify(path)
    codes, pictograms, signal_word = EXPECTED_OUTPUT[path.stem]
    assert [s.code for s in classification.label.hazard_statements] == codes
    assert classification.label.pictograms == pictograms
    assert classification.label.signal_word == signal_word


def test_hydrochloric_acid_uses_its_specific_concentration_limits() -> None:
    """11.5% HCl is irritant, not corrosive, because of the Annex VI SCLs.

    Without them the generic 5% limit makes the mixture Skin Corr. 1B (H314), which is what
    this engine produced before the curated data existed. The Annex VI band puts Skin Irrit. 2
    at 10% <= C < 25%, so the concentration policy's 11.5% stays inside the irritant band.
    """
    classification, _ = classify(REPO_ROOT / "eval" / "mixtures" / "m3_hydrochloric_acid_10.yaml")
    codes = {s.code for s in classification.label.hazard_statements}
    assert "H314" not in codes
    assert {"H315", "H319", "H335"} <= codes
    skin = next(
        h for h in classification.hazards if h.hazard_class.value == "skin_corrosion_irritation"
    )
    assert "11.5%/10%" in skin.derivation.computation
    assert any("SCL" in (i.note or "") for i in skin.derivation.inputs)


def test_sodium_hypochlorite_applies_the_acute_m_factor() -> None:
    """M = 10 on the acute class carries 10% well over the 25% summation threshold."""
    classification, _ = classify(REPO_ROOT / "eval" / "mixtures" / "m4_sodium_hypochlorite_5.yaml")
    acute = next(h for h in classification.hazards if h.hazard_class.value == "aquatic_acute")
    assert acute.h_code == "H400"
    assert "10 x 10%/25%" in acute.derivation.computation
    assert acute.derivation.inputs[0].value == 10.0


def test_formalin_gets_h335_from_the_scl_band() -> None:
    """37% formaldehyde is STOT SE 3 through its Annex VI band, as real formalin SDSs are.

    Formaldehyde carries no STOT SE 3 classification of its own; the band in its limits column
    is what classifies the mixture, and the derivation must say so.
    """
    classification, _ = classify(REPO_ROOT / "eval" / "mixtures" / "m5_formalin_37.yaml")
    assert "H335" in {s.code for s in classification.label.hazard_statements}
    hazard = next(h for h in classification.hazards if h.h_code == "H335")
    assert hazard.category == "3"
    notes = [i.note or "" for i in hazard.derivation.inputs]
    assert any(
        "classified via Annex VI SCL band (substance not classified for this class)" in note
        for note in notes
    )
    assert any("limit 5%" in note for note in notes)
