"""The real evaluation: six mixtures, the frozen ground truths, the committed categories.

One test for the whole thing, because it runs six documents through the full graph. What it
holds is that the measurement is complete and internally consistent — not that the numbers are
good. A number here moving is a finding, not a failure; the test fails only if the measurement
stops making sense.
"""

from pathlib import Path

import pytest

from sds_agent.evaluation import (
    UNRECOGNISED_CASE_ID,
    UNRECOGNISED_NAME,
    EvalReport,
    mixture_files,
    results_json,
    run_eval,
    sds_eval_markdown,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def report() -> EvalReport:
    """One real evaluation run, shared by the assertions below."""
    return run_eval()


def test_every_mixture_is_measured(report: EvalReport) -> None:
    """All six, each against its own frozen record."""
    assert [result.id for result in report.results] == [path.stem for path in mixture_files()]
    assert len(report.results) == 6
    for result in report.results:
        assert result.classification.expected, f"{result.id} has no expected codes"
        assert result.product_name, f"{result.id} lost its product name"
        assert len(result.completeness) == 16


def test_the_totals_are_the_sum_of_the_parts(report: EvalReport) -> None:
    """The headline figure is arithmetic over the per-mixture rows, not a separate count."""
    totals = report.totals
    assert totals.expected == sum(len(r.classification.expected) for r in report.results)
    assert totals.matched == sum(len(r.classification.matched) for r in report.results)
    assert totals.missing == sum(len(r.classification.missing) for r in report.results)
    assert totals.extra == sum(len(r.classification.extra) for r in report.results)
    assert totals.matched + totals.missing == totals.expected
    assert totals.matched + totals.extra == totals.ours


def test_every_mismatch_is_explained(report: EvalReport) -> None:
    """The point of the categories file. An uncategorised miss means the file is behind."""
    uncategorised = [
        f"{item.mixture} {item.h_code} {item.direction}" for item in report.mismatches.uncategorised
    ]
    assert not uncategorised, f"no entry in eval/mismatch_categories.yaml for: {uncategorised}"
    assert not report.mismatches.stale_entries, report.mismatches.stale_entries
    assert sum(report.mismatches.by_category.values()) == (
        report.totals.missing + report.totals.extra
    )


def test_every_mismatch_carries_its_evidence(report: EvalReport) -> None:
    """A category with nothing behind it would be a guess with a label on it."""
    for item in report.mismatches.mismatches:
        assert item.reason, item.h_code
        assert item.evidence, item.h_code


def test_the_unrecognised_component_case_passes(report: EvalReport) -> None:
    """The case #44 fixed: an unknown name must make the run say so, not produce an empty sheet."""
    cases = {case.id: case for case in report.extra_cases}
    case = cases[UNRECOGNISED_CASE_ID]

    assert case.passed, case.reasons
    assert case.status == "needs_review"
    assert case.unidentified_components == [UNRECOGNISED_NAME]
    assert any(UNRECOGNISED_NAME in reason for reason in case.reasons)


def test_the_manifest_describes_this_run(report: EvalReport) -> None:
    """Including the grounding state, which is the difference between two identical sheets."""
    manifest = report.manifest
    assert manifest["mode"] in {"template", "llm"}
    assert manifest["grounding"]
    assert manifest["data_versions"]["substance_snapshot_id"].startswith("substances.json@")


def test_the_committed_report_matches_a_fresh_run(report: EvalReport) -> None:
    """``eval/reports/eval_results.*`` are committed, so they must not drift from the code.

    Compared on the result rather than the whole file: the timestamp, the run durations and
    the commit move on every run and say nothing about whether the measurement changed.
    """
    import json

    committed_path = REPO_ROOT / "eval" / "reports" / "eval_results.json"
    if not committed_path.is_file():  # pragma: no cover - only before the first run
        pytest.skip("eval/reports/eval_results.json has not been generated yet")
    committed = json.loads(committed_path.read_text(encoding="utf-8"))
    fresh = results_json(report)

    assert committed["totals"]["expected"] == fresh["totals"]["expected"]
    assert committed["totals"]["matched"] == fresh["totals"]["matched"]
    assert committed["totals"]["missing"] == fresh["totals"]["missing"]
    assert committed["totals"]["extra"] == fresh["totals"]["extra"]
    assert committed["mismatches"]["by_category"] == fresh["mismatches"]["by_category"]
    assert [r["classification"]["ours"] for r in committed["results"]] == [
        r["classification"]["ours"] for r in fresh["results"]
    ]


def test_the_markdown_renders_without_a_gap(report: EvalReport) -> None:
    """Every section present, and no unrendered placeholder."""
    text = sds_eval_markdown(report)
    for heading in (
        "## Why the misses happen",
        "## Classification",
        "## Signal word and pictograms",
        "## Precautionary statements (reported, not scored)",
        "## Verification",
        "## Section completeness (reported separately)",
        "## Extra case",
    ):
        assert heading in text, heading
    assert "{" not in text.replace("{}", ""), "an unformatted placeholder reached the report"
