"""Label building: dataset lookups, pictogram precedence and statement redundancy."""

import json

import pytest

from sds_agent.models import (
    Confidence,
    Derivation,
    HazardClass,
    LabelElements,
    MixtureClassification,
    MixtureHazard,
    SubstanceRecord,
)
from sds_agent.rule_engine import classify_hazards
from sds_agent.rule_engine.label import (
    base_h_code,
    build_label,
    build_mixture_classification,
    load_ghs_codes,
    lookup_hazard_statement,
)
from tests.unit.rule_engine.conftest import mixture


def hazard(
    hazard_class: HazardClass,
    category: str,
    h_code: str,
    confidence: Confidence = "high",
) -> MixtureHazard:
    """A minimal mixture hazard for label tests."""
    return MixtureHazard(
        hazard_class=hazard_class,
        category=category,
        h_code=h_code,
        derivation=Derivation(
            rule_id="test.fixture",
            inputs=[],
            computation="fixture",
            citation="test fixture",
            margin_unit="not_applicable",
        ),
        confidence=confidence,
    )


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------


def test_dataset_loads_with_metadata() -> None:
    """The generated dataset is present and says where it came from."""
    dataset = load_ghs_codes()
    assert dataset["metadata"]["source_url"] == "https://pubchem.ncbi.nlm.nih.gov/ghs/"
    assert dataset["metadata"]["ghs_revision"].startswith("Rev.")
    assert dataset["metadata"]["retrieved_date"]
    assert len(dataset["hazard_statements"]) > 80
    assert len(dataset["precautionary_statements"]) > 100


@pytest.mark.parametrize(
    ("code", "pictogram", "signal_word"),
    [
        ("H225", "GHS02", "Danger"),
        ("H319", "GHS07", "Warning"),
        ("H314", "GHS05", "Danger"),
    ],
)
def test_dataset_spot_checks(code: str, pictogram: str, signal_word: str) -> None:
    """Spot-checked codes carry the pictogram and signal word the dataset states."""
    entry = load_ghs_codes()["hazard_statements"][code]
    assert entry["pictograms"] == [pictogram]
    assert entry["signal_word"] == signal_word
    assert entry["text"]


def test_every_dataset_statement_has_text() -> None:
    """No entry may be present without wording."""
    dataset = load_ghs_codes()
    assert all(entry["text"].strip() for entry in dataset["hazard_statements"].values())
    assert all(entry["text"].strip() for entry in dataset["precautionary_statements"].values())


def test_dataset_is_valid_json_on_disk() -> None:
    """The committed file is plain JSON, so no network is needed at runtime."""
    from importlib import resources

    source = resources.files("sds_agent.rule_engine.data").joinpath("ghs_codes.json")
    with source.open(encoding="utf-8") as handle:
        assert json.load(handle)["hazard_statements"]


# --------------------------------------------------------------------------------------
# Suffix handling
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected"),
    [("H360FD", "H360"), ("H360", "H360"), ("H314", "H314"), ("EUH071", "EUH071")],
)
def test_base_h_code(code: str, expected: str) -> None:
    """Suffix letters are stripped to reach the base code."""
    assert base_h_code(code) == expected


def test_suffixed_code_found_exactly_needs_no_note() -> None:
    """H360FD is in the dataset, so it resolves without a fallback note."""
    entry, note = lookup_hazard_statement("H360FD")
    assert entry is not None
    assert note is None
    assert entry["pictograms"] == ["GHS08"]


def test_unknown_suffix_falls_back_to_base_code_with_a_note() -> None:
    """An unlisted suffix uses the base code, and says so."""
    entry, note = lookup_hazard_statement("H360XY")
    assert entry is not None
    assert note is not None
    assert "base code H360" in note
    assert entry["signal_word"] == "Danger"


def test_unknown_code_is_omitted_with_a_note() -> None:
    """A code that is not in the dataset contributes nothing, and says so."""
    label, notes = build_label([hazard(HazardClass.CARCINOGENICITY, "1A", "H999")])
    assert label.hazard_statements == []
    assert label.pictograms == []
    assert any("H999 omitted" in note for note in notes)


def test_suffixed_hazard_builds_a_label() -> None:
    """A suffixed reproductive code produces a full label."""
    label, _ = build_label([hazard(HazardClass.REPRODUCTIVE_TOXICITY, "1B", "H360FD")])
    assert label.pictograms == ["GHS08"]
    assert label.signal_word == "Danger"
    assert [s.code for s in label.hazard_statements] == ["H360FD"]


# --------------------------------------------------------------------------------------
# Pictogram precedence
# --------------------------------------------------------------------------------------


def test_ghs06_removes_ghs07() -> None:
    """Rule (a): the skull displaces the exclamation mark outright."""
    label, notes = build_label(
        [
            hazard(HazardClass.ACUTE_TOXICITY_INHALATION, "3", "H331"),
            hazard(HazardClass.SKIN_CORROSION_IRRITATION, "2", "H315"),
        ]
    )
    assert label.pictograms == ["GHS06"]
    assert any("GHS07 omitted: GHS06 present" in note for note in notes)
    assert any("1.4.10.5.3.1" in note for note in notes)


def test_ghs05_removes_ghs07_for_irritation_only() -> None:
    """Rule (b): corrosion displaces the exclamation mark raised by eye irritation."""
    label, notes = build_label(
        [
            hazard(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314"),
            hazard(HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "2", "H319"),
        ]
    )
    assert label.pictograms == ["GHS05"]
    assert any("not used for H319" in note for note in notes)


def test_ghs05_keeps_ghs07_for_stot_se_3() -> None:
    """Rule (b) does not reach H335, so the exclamation mark stays."""
    label, notes = build_label(
        [
            hazard(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314"),
            hazard(HazardClass.STOT_SINGLE_EXPOSURE, "3", "H335"),
        ]
    )
    assert label.pictograms == ["GHS05", "GHS07"]
    assert not any("GHS07 omitted" in note for note in notes)


def test_respiratory_sensitiser_removes_ghs07_for_skin_sensitisation() -> None:
    """Rule (c): GHS08 from H334 displaces the exclamation mark raised by H317."""
    label, notes = build_label(
        [
            hazard(HazardClass.RESPIRATORY_SENSITISATION, "1", "H334"),
            hazard(HazardClass.SKIN_SENSITISATION, "1", "H317"),
        ]
    )
    assert label.pictograms == ["GHS08"]
    assert any("not used for H317" in note for note in notes)
    assert any("respiratory sensitisation" in note for note in notes)


def test_respiratory_sensitiser_keeps_ghs07_for_narcosis() -> None:
    """Rule (c) does not reach H336, so the exclamation mark stays."""
    label, _ = build_label(
        [
            hazard(HazardClass.RESPIRATORY_SENSITISATION, "1", "H334"),
            hazard(HazardClass.STOT_SINGLE_EXPOSURE, "3", "H336"),
        ]
    )
    assert label.pictograms == ["GHS07", "GHS08"]


def test_carcinogen_ghs08_does_not_displace_ghs07() -> None:
    """Rule (c) applies only to respiratory sensitisation, not to any GHS08."""
    label, _ = build_label(
        [
            hazard(HazardClass.CARCINOGENICITY, "1B", "H350"),
            hazard(HazardClass.SKIN_SENSITISATION, "1", "H317"),
        ]
    )
    assert label.pictograms == ["GHS07", "GHS08"]


def test_pictograms_are_sorted() -> None:
    """Pictograms come back in GHS01-GHS09 order."""
    label, _ = build_label(
        [
            hazard(HazardClass.AQUATIC_CHRONIC, "1", "H410"),
            hazard(HazardClass.FLAMMABLE_LIQUID, "2", "H225"),
            hazard(HazardClass.CARCINOGENICITY, "1B", "H350"),
        ]
    )
    assert label.pictograms == ["GHS02", "GHS08", "GHS09"]


# --------------------------------------------------------------------------------------
# Signal word
# --------------------------------------------------------------------------------------


def test_danger_beats_warning() -> None:
    """One Danger hazard makes the whole label Danger."""
    label, _ = build_label(
        [
            hazard(HazardClass.SKIN_CORROSION_IRRITATION, "2", "H315"),
            hazard(HazardClass.CARCINOGENICITY, "1B", "H350"),
        ]
    )
    assert label.signal_word == "Danger"


def test_warning_only() -> None:
    """Warning stands when nothing raises Danger."""
    label, _ = build_label([hazard(HazardClass.SKIN_CORROSION_IRRITATION, "2", "H315")])
    assert label.signal_word == "Warning"


def test_no_hazards_gives_an_empty_label() -> None:
    """An unclassified mixture produces an empty label and no notes."""
    label, notes = build_label([])
    assert label == LabelElements()
    assert label.signal_word is None
    assert label.pictograms == []
    assert label.hazard_statements == []
    assert label.precautionary_statements == []
    assert notes == []


def test_statement_without_signal_word_keeps_none() -> None:
    """H413 carries no signal word in the dataset, so the label has none."""
    label, _ = build_label([hazard(HazardClass.AQUATIC_CHRONIC, "4", "H413")])
    assert load_ghs_codes()["hazard_statements"]["H413"]["signal_word"] is None
    assert label.signal_word is None
    assert [s.code for s in label.hazard_statements] == ["H413"]


# --------------------------------------------------------------------------------------
# Statement redundancy
# --------------------------------------------------------------------------------------


def test_h318_omitted_when_h314_present() -> None:
    """H314 covers serious eye damage, so H318 is dropped with an explanation."""
    label, notes = build_label(
        [
            hazard(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314"),
            hazard(HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "1", "H318"),
        ]
    )
    codes = [s.code for s in label.hazard_statements]
    assert codes == ["H314"]
    assert any("H318 omitted: H314 is present" in note for note in notes)


def test_h400_omitted_when_h410_present() -> None:
    """H410 covers acute aquatic toxicity, so H400 is dropped with an explanation."""
    label, notes = build_label(
        [
            hazard(HazardClass.AQUATIC_ACUTE, "1", "H400"),
            hazard(HazardClass.AQUATIC_CHRONIC, "1", "H410"),
        ]
    )
    codes = [s.code for s in label.hazard_statements]
    assert codes == ["H410"]
    assert any("H400 omitted: H410 is present" in note for note in notes)


def test_h318_kept_without_h314() -> None:
    """The redundancy rule only fires when the covering statement is there."""
    label, _ = build_label([hazard(HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, "1", "H318")])
    assert [s.code for s in label.hazard_statements] == ["H318"]


def test_hazard_statements_are_sorted_and_deduplicated() -> None:
    """Statements come back once each, in code order."""
    label, _ = build_label(
        [
            hazard(HazardClass.CARCINOGENICITY, "1B", "H350"),
            hazard(HazardClass.FLAMMABLE_LIQUID, "2", "H225"),
            hazard(HazardClass.STOT_SINGLE_EXPOSURE, "3", "H335"),
            hazard(HazardClass.STOT_SINGLE_EXPOSURE, "3", "H335"),
        ]
    )
    assert [s.code for s in label.hazard_statements] == ["H225", "H335", "H350"]


# --------------------------------------------------------------------------------------
# Precautionary statements
# --------------------------------------------------------------------------------------


def test_precautionary_statements_are_deduplicated_sorted_and_texted() -> None:
    """P-codes are unioned across hazards, sorted numerically, and all carry dataset text."""
    label, _ = build_label(
        [
            hazard(HazardClass.FLAMMABLE_LIQUID, "2", "H225"),
            hazard(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314"),
        ]
    )
    codes = [s.code for s in label.precautionary_statements]
    assert codes == sorted(set(codes), key=lambda c: (int(c.split("+")[0][1:]), c))
    assert len(codes) == len(set(codes))
    assert all(s.text.strip() for s in label.precautionary_statements)


def test_precautionary_statements_come_from_dropped_statements_too() -> None:
    """A dropped hazard statement contributes no P-codes of its own."""
    dataset = load_ghs_codes()
    label, _ = build_label(
        [
            hazard(HazardClass.AQUATIC_ACUTE, "1", "H400"),
            hazard(HazardClass.AQUATIC_CHRONIC, "1", "H410"),
        ]
    )
    expected = {
        code
        for group in dataset["hazard_statements"]["H410"]["precautionary_codes"].values()
        for code in group
    }
    assert {s.code for s in label.precautionary_statements} == expected


def test_combined_precautionary_text_is_composed_from_its_parts() -> None:
    """A combined code's text is the concatenation of the atomic statements."""
    dataset = load_ghs_codes()["precautionary_statements"]
    combined = dataset["P301+P330+P331"]
    assert combined["text_source"] == "composed"
    assert combined["composed_from"] == ["P301", "P330", "P331"]
    assert combined["text"] == " ".join(dataset[part]["text"] for part in ("P301", "P330", "P331"))


def test_unresolved_precautionary_code_is_omitted_with_a_note() -> None:
    """A referenced P-code with no text on the source page is omitted, not invented."""
    dataset = load_ghs_codes()
    unresolved = dataset["metadata"]["unresolved_precautionary_codes"]
    assert unresolved, "expected the dataset to record at least one unresolved P-code"
    carriers = [
        code
        for code, entry in dataset["hazard_statements"].items()
        if any(unresolved[0] in group for group in entry["precautionary_codes"].values())
    ]
    assert carriers
    label, notes = build_label([hazard(HazardClass.OXIDISING_LIQUID, "1", carriers[0])])
    assert unresolved[0] not in {s.code for s in label.precautionary_statements}
    assert any(f"{unresolved[0]} omitted" in note for note in notes)


# --------------------------------------------------------------------------------------
# Assembly, end to end
# --------------------------------------------------------------------------------------


def test_build_mixture_classification_end_to_end(
    hydrogen_chloride: SubstanceRecord, water: SubstanceRecord, capsys
) -> None:
    """The 10% hydrogen chloride fixture classifies and labels into a valid model."""
    result = classify_hazards(
        mixture(("chlorane", 10.0), ("oxidane", 90.0)),
        {"chlorane": hydrogen_chloride, "oxidane": water},
    )
    classification, notes = build_mixture_classification(result)

    assert isinstance(classification, MixtureClassification)
    assert classification.rule_pack == "un-ghs-rev11-clp-aligned"
    assert classification.hazards == result.hazards
    assert classification.data_gaps == result.data_gaps
    assert classification.label.signal_word == "Warning"
    assert classification.label.pictograms == ["GHS07"]
    assert [s.code for s in classification.label.hazard_statements] == ["H315", "H319"]
    assert classification.label.precautionary_statements

    restored = MixtureClassification.model_validate_json(classification.model_dump_json())
    assert restored == classification

    with capsys.disabled():
        print("\n--- MixtureClassification for hydrogen chloride 10% w/w (TEST FIXTURE) ---")
        print(classification.model_dump_json(indent=2))
        print(f"--- label notes: {notes or 'none'} ---")


def test_end_to_end_label_for_a_corrosive_mixture(
    skin_corr_1a: SubstanceRecord, water: SubstanceRecord
) -> None:
    """A corrosive mixture labels as Danger with GHS05 and H314."""
    result = classify_hazards(
        mixture(("skin-corr-1a", 10.0), ("oxidane", 90.0)),
        {"skin-corr-1a": skin_corr_1a, "oxidane": water},
    )
    classification, _ = build_mixture_classification(result)
    assert classification.label.signal_word == "Danger"
    assert classification.label.pictograms == ["GHS05"]
    assert [s.code for s in classification.label.hazard_statements] == ["H314"]
