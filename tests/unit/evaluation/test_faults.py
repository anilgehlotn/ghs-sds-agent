"""Fault injection: the application is deterministic, and attribution is honest.

The measurement is a difference between two check runs, so the two things that could silently
ruin it are a fault that does not apply the same way twice and a baseline finding credited to
a fault. Both are tested here. One real mixture (m3, two components, three hazards) stands in
for all six; the whole 26-fault run is `tests/integration/test_fault_injection.py`.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from sds_agent.evaluation import (
    FaultCatalogue,
    FaultedDocument,
    apply_fault,
    attribute,
    check_registry,
    load_faults,
    run_fault_injection,
    run_layers,
    write_fault_report,
)
from sds_agent.evaluation.fault_runner import LayerOutcome, issue_key
from sds_agent.evaluation.faults import MUTATORS, Fault
from sds_agent.evaluation.ground_truth import load_mixture
from sds_agent.graph import final_state

M3 = "m3_hydrochloric_acid_10"
MIXTURE_DIR = Path("eval/mixtures")


@pytest.fixture(scope="module")
def run() -> Any:
    """One finished m3 document, shared by the tests below."""
    mixture = load_mixture(MIXTURE_DIR / f"{M3}.yaml")
    state = final_state(mixture)
    return state, mixture


@pytest.fixture
def document(run: Any) -> FaultedDocument:
    """The clean document, as the graph produced it."""
    return FaultedDocument(sds=run[0].sds)


@pytest.fixture
def baseline(run: Any, document: FaultedDocument) -> LayerOutcome:
    """What the layers say about the clean document."""
    state, mixture = run
    return run_layers(document, state.classification, mixture)


# ------------------------------------------------------------------------------------------
# The catalogue
# ------------------------------------------------------------------------------------------


def test_the_committed_catalogue_and_the_mutators_match_exactly() -> None:
    """Strictly, both ways, for the committed file.

    A declaration with no mutator would be a fault counted as uncaught without being run. A
    mutator with no declaration would be a fault whose expected layer was never written down,
    which is the one thing this measurement cannot do without.
    """
    catalogue = load_faults()
    check_registry(catalogue, strict=True)
    assert len(catalogue.faults) == len(MUTATORS) >= 20, "the brief asks for 20 to 30 faults"


def test_a_subset_catalogue_is_allowed_to_run() -> None:
    """Running some of the faults is legitimate; running a fault that does not exist is not."""
    catalogue = FaultCatalogue(faults=[load_faults().faults[0]])
    check_registry(catalogue)
    with pytest.raises(ValueError, match="mutators with no declaration"):
        check_registry(catalogue, strict=True)


def test_a_declared_fault_with_no_mutator_is_refused() -> None:
    """Otherwise a fault could be declared, never run, and counted as nothing."""
    catalogue = FaultCatalogue(
        faults=[
            Fault(
                id="not_implemented",
                mixture=M3,
                category="classification",
                description="a fault that was declared but never given a mechanism",
                expected_layer="L1",
            )
        ]
    )
    with pytest.raises(ValueError, match="declared with no mutator"):
        check_registry(catalogue)


def test_every_fault_declares_a_layer_or_says_none() -> None:
    """The declaration is the whole point: it is written before the run and not edited after."""
    for fault in load_faults().faults:
        assert fault.expected_layer in {"L0", "L1", "L2", "L3", "L4", "L5", "none"}
        assert fault.mixture.startswith("m"), fault.id
        assert len(fault.description) > 25, fault.id


def test_two_faults_may_not_share_an_id() -> None:
    """One id, one result; two would overwrite each other."""
    one = {
        "id": "same",
        "mixture": M3,
        "category": "classification",
        "description": "a fault declared twice under one identifier, which cannot be",
        "expected_layer": "L1",
    }
    with pytest.raises(ValidationError):
        FaultCatalogue.model_validate({"faults": [one, dict(one)]})


# ------------------------------------------------------------------------------------------
# Applying a fault
# ------------------------------------------------------------------------------------------


def test_applying_a_fault_is_deterministic(document: FaultedDocument) -> None:
    """The same command has to give the same result, so the same fault must give one document."""
    first = apply_fault("comp_concentration_changed", document)
    second = apply_fault("comp_concentration_changed", document)
    assert first.sds.model_dump(mode="json") == second.sds.model_dump(mode="json")
    assert first.dropped == second.dropped


def test_applying_a_fault_does_not_touch_the_original(document: FaultedDocument) -> None:
    """Every fault after the first one would otherwise be measured against a faulted baseline."""
    before = document.sds.model_dump(mode="json")
    apply_fault("comp_component_dropped", document)
    apply_fault("comp_concentration_changed", document)
    assert document.sds.model_dump(mode="json") == before


def test_every_fault_changes_the_document_it_is_applied_to(run: Any) -> None:
    """A fault that changes nothing would be reported as a miss and mean nothing.

    Checked for the faults declared against m3; the integration test covers the rest by
    running them.
    """
    state, _ = run
    document = FaultedDocument(sds=state.sds)
    before = document.sds.model_dump(mode="json")
    for fault in load_faults().faults:
        if fault.mixture != M3:
            continue
        faulted = apply_fault(fault.id, document)
        assert faulted.sds.model_dump(mode="json") != before or faulted.dropped, fault.id


def test_a_dropped_section_leaves_the_sheet_intact_and_the_map_short(
    document: FaultedDocument,
) -> None:
    """A validated sheet cannot omit a section, so the fault applies to what L5 receives."""
    faulted = apply_fault("cross_missing_section", document)
    assert 12 not in faulted.sections
    assert len(faulted.sections) == 15
    assert faulted.sds.section(12) is not None, "the sheet itself is still whole"


# ------------------------------------------------------------------------------------------
# Attribution
# ------------------------------------------------------------------------------------------


def test_the_clean_document_catches_no_faults(baseline: LayerOutcome) -> None:
    """Compared with itself, a document produces nothing new — the floor of the measurement."""
    new_errors, new_checks, turned = attribute(baseline, baseline)
    assert new_errors == []
    assert new_checks == []
    assert turned is False


def test_attribution_ignores_what_the_clean_document_already_reports() -> None:
    """A fault inherits none of the baseline's findings, however many there are."""
    clean = LayerOutcome(
        error_keys=["L2|L2.flammable.handling_keeps_from_ignition|7|safe_handling"],
        warning_keys=["L4|L4.auditor.completeness|1|None"],
        status="needs_review",
        failed_checks=["L5.verification.no_unresolved_failures"],
    )
    faulted = LayerOutcome(
        error_keys=[
            "L2|L2.flammable.handling_keeps_from_ignition|7|safe_handling",
            "L1|L1.label.signal_word_mismatch|2|classification.label.signal_word",
        ],
        warning_keys=["L4|L4.auditor.completeness|1|None"],
        status="needs_review",
        failed_checks=[
            "L5.verification.no_unresolved_failures",
            "L5.classification.matches_rule_engine",
        ],
    )

    new_errors, new_checks, turned = attribute(clean, faulted)

    assert new_errors == ["L1|L1.label.signal_word_mismatch|2|classification.label.signal_word"]
    assert new_checks == ["L5.classification.matches_rule_engine"]
    assert turned is False, "the clean document was already needs_review, so nothing turned"


def test_a_finding_is_identified_by_its_rule_and_place_not_its_message() -> None:
    """The message carries the faulted value, so including it would make every finding new."""
    from sds_agent.models import VerificationIssue

    first = VerificationIssue(
        layer="L1", section=2, field="x", rule_id="L1.r", message="is 5", severity="error"
    )
    second = first.model_copy(update={"message": "is 7"})
    assert issue_key(first) == issue_key(second)


def test_a_real_fault_is_caught_and_the_clean_run_is_not(run: Any, document: Any) -> None:
    """End to end over one fault: the difference is the signal."""
    state, mixture = run
    clean = run_layers(document, state.classification, mixture)
    faulted = run_layers(
        apply_fault("comp_concentration_changed", document), state.classification, mixture
    )

    new_errors, new_checks, _ = attribute(clean, faulted)
    assert any("L0.composition.concentration_mismatch" in key for key in new_errors)
    assert attribute(clean, clean) == ([], [], False)


# ------------------------------------------------------------------------------------------
# The reports
# ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_report(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """A fault run over a catalogue of three faults on one mixture."""
    directory = tmp_path_factory.mktemp("faults")
    declared = [
        {
            "id": fault_id,
            "mixture": M3,
            "category": category,
            "description": description,
            "expected_layer": layer,
        }
        for fault_id, category, layer, description in (
            (
                "comp_concentration_changed",
                "composition",
                "L0",
                "Report hydrogen chloride at 25 % where 11.5 % was supplied, as the real one does",
            ),
            (
                "num_exposure_limit",
                "invented_number",
                "L5",
                "Put an unsourced occupational exposure limit in Section 8 of this document",
            ),
            (
                "prose_induce_vomiting",
                "plausible_wording",
                "none",
                "Advise inducing vomiting after swallowing a corrosive, which nothing targets",
            ),
        )
    ]
    path = directory / "faults.yaml"
    path.write_text(yaml.safe_dump({"faults": declared}), encoding="utf-8")
    return run_fault_injection(faults_path=path, grounding=None), directory


def test_both_report_files_are_written(small_report: Any) -> None:
    """The command's whole output is these two files."""
    report, directory = small_report
    written = write_fault_report(report, directory / "reports")

    assert written["json"].is_file() and written["markdown"].is_file()
    text = written["markdown"].read_text(encoding="utf-8")
    assert text.startswith("# Fault injection — ")
    assert "## Headline" in text
    assert "## Every fault" in text
    assert "## The clean documents" in text

    import json

    payload = json.loads(written["json"].read_text(encoding="utf-8"))
    assert payload["schema"] == "sds-agent/fault-injection/v1"
    assert payload["headline"]["faults"] == 3
    assert payload["manifest"]["layers_unavailable"]


def test_the_headline_splits_designed_for_from_not(small_report: Any) -> None:
    """Two numbers, because they answer different questions about the verifier."""
    report, _ = small_report
    assert report.split(True) == (2, 2), "the L0 and L5 faults were caught"
    assert report.split(False) == (0, 1), "nothing targets the prose fault"
    assert [result.outcome for result in report.results] == [
        "caught_expected",
        "caught_expected",
        "missed",
    ]


def test_a_miss_says_why_and_what_would_catch_it(small_report: Any) -> None:
    """A miss with no explanation is not a measurement."""
    report, _ = small_report
    missed = report.missed
    assert len(missed) == 1
    assert "No rule exists" in missed[0].note
    assert "forbidden-phrase" in missed[0].note, "and names the fix, without implementing it"
