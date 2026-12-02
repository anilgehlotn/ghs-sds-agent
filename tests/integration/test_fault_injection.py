"""The real fault injection: 26 faults, six finished documents, the committed declarations.

One test for the whole run, because it classifies five mixtures and re-checks 26 faulted
copies. What it holds is that the measurement stays coherent — every fault applied, every
miss explained, nothing credited to a layer that did not raise it. The catch rate itself is a
result: a number moving here is a finding, not a failure.
"""

import json
from pathlib import Path

import pytest

from sds_agent.evaluation import (
    FaultReport,
    fault_json,
    fault_markdown,
    load_faults,
    run_fault_injection,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def report() -> FaultReport:
    """One real fault-injection run."""
    return run_fault_injection()


def test_every_declared_fault_was_run(report: FaultReport) -> None:
    """26 declarations, 26 results, in the order declared."""
    declared = [fault.id for fault in load_faults().faults]
    assert [result.id for result in report.results] == declared
    assert 20 <= len(declared) <= 30, "the brief asks for 20 to 30"


def test_the_clean_documents_carry_no_error_findings(report: FaultReport) -> None:
    """The floor of the measurement.

    If a clean document already had error-level findings, attribution would be guesswork for
    every fault on that mixture. They are all approved, with advisory auditor notes only.
    """
    for mixture, outcome in report.clean.items():
        assert outcome.status == "approved", f"{mixture}: {outcome.failed_checks}"
        assert outcome.error_keys == [], f"{mixture}: {outcome.error_keys}"
        assert outcome.failed_checks == [], f"{mixture}: {outcome.failed_checks}"


def test_every_caught_fault_names_the_layer_that_caught_it(report: FaultReport) -> None:
    """A catch with no layer, or a layer with no finding, would be a bookkeeping error."""
    for result in report.caught:
        assert result.caught_by, result.id
        assert result.new_findings or result.new_failed_checks, result.id
        if result.new_findings:
            assert any(layer != "L5" for layer in result.caught_by), result.id


def test_every_miss_is_explained_and_names_a_fix(report: FaultReport) -> None:
    """A miss is the most informative result here, and worthless without the reason."""
    for result in report.missed:
        assert len(result.note) > 60, result.id
        assert result.caught_by == []
        assert result.new_findings == []


def test_no_fault_is_credited_to_the_layer_it_did_not_trip(report: FaultReport) -> None:
    """``caught_expected`` has to mean the declared layer actually raised something."""
    for result in report.results:
        if result.outcome == "caught_expected":
            assert result.expected_layer in result.caught_by, result.id
        if result.outcome == "caught_other":
            assert result.expected_layer not in result.caught_by, result.id


def test_the_headline_adds_up(report: FaultReport) -> None:
    """Caught plus missed plus not-verifiable is every fault, counted once."""
    assert len(report.caught) + len(report.missed) + len(report.not_verifiable) == len(
        report.results
    )
    designed_caught, designed_total = report.split(True)
    other_caught, other_total = report.split(False)
    assert designed_total + other_total == len(report.verifiable)
    assert designed_caught + other_caught == len(report.caught)


def test_the_run_is_deterministic() -> None:
    """The same command gives the same result, which a measurement has to."""
    first = fault_json(run_fault_injection())
    second = fault_json(run_fault_injection())
    for payload in (first, second):
        payload.pop("created_at")
        payload.pop("elapsed_seconds")
        for result in payload["results"]:
            result.pop("status", None)
    assert first == second


def test_the_committed_report_matches_a_fresh_run(report: FaultReport) -> None:
    """``eval/reports/fault_injection.*`` are committed, so they must not drift.

    Compared on the faults that do not depend on the retrieval index. The committed report is
    generated on a machine that has the index; the suite deliberately runs without it (#45),
    so the two L3 provision faults are ``caught`` there and ``not_verifiable`` here. Skipping
    the whole comparison over that difference would leave the committed numbers unchecked,
    which is the thing this test exists to prevent.
    """
    committed_path = REPO_ROOT / "eval" / "reports" / "fault_injection.json"
    if not committed_path.is_file():  # pragma: no cover - only before the first run
        pytest.skip("eval/reports/fault_injection.json has not been generated yet")
    committed = json.loads(committed_path.read_text(encoding="utf-8"))
    fresh = fault_json(report)

    def index_independent(payload: dict) -> dict[str, str]:
        """Each fault's outcome, leaving out the ones L3's index decides."""
        return {
            result["id"]: result["outcome"]
            for result in payload["results"]
            if result["expected_layer"] != "L3"
        }

    assert index_independent(committed) == index_independent(fresh)
    assert committed["headline"]["faults"] == fresh["headline"]["faults"]
    assert committed["headline"]["missed"] == fresh["headline"]["missed"]
    assert committed["headline"]["not_designed_for"] == fresh["headline"]["not_designed_for"], (
        "the faults no rule targets do not depend on the index"
    )


def test_the_markdown_renders_every_section(report: FaultReport) -> None:
    """Including the misses and the clean baseline, which are the parts worth reading."""
    text = fault_markdown(report)
    for heading in (
        "## Headline",
        "### Caught per layer",
        "### Expected layer against actual",
        "## Every fault",
        "## Misses",
        "## The clean documents",
    ):
        assert heading in text, heading
