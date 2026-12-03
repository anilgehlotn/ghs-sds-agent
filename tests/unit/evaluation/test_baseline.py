"""The baseline's testable parts: the prompt, the scoring, and rescoring without a key.

No provider is called here. The suite runs in template mode with the keys cleared
(``tests/conftest.py``), so what is tested is everything around the call: that the briefing
really carries the data the baseline is supposed to be given, that an invented code is told
from a case-mangled real one, and that the published numbers can be rebuilt from the saved
answers — which is how a reviewer with no key checks them.
"""

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from sds_agent.evaluation.baseline import (
    RAW_JSON,
    SYSTEM_PROMPT,
    USER_TEMPLATE,
    BaselineAnswer,
    BaselineHazard,
    base_code,
    build_messages,
    component_h_codes,
    invented_codes,
    numeric_claims,
    render_substance,
    rescore_from_raw,
)
from sds_agent.evaluation.ground_truth import load_mixture
from sds_agent.graph.nodes import snapshot_provider

M4 = Path("eval/mixtures/m4_sodium_hypochlorite_5.yaml")
REPORT_DIR = Path("eval/reports")


@pytest.fixture
def m4() -> tuple:
    """The m4 mixture and its resolved records, as the baseline is given them."""
    mixture = load_mixture(M4)
    return mixture, snapshot_provider()(mixture)


# ------------------------------------------------------------------------------------------
# The briefing
# ------------------------------------------------------------------------------------------


def test_the_prompt_carries_the_components_and_their_concentrations(m4: tuple) -> None:
    """The baseline is scored against the system, so it must be given what the system has."""
    mixture, substances = m4
    messages = build_messages(mixture, substances, [])
    user = messages[-1]["content"]

    assert "sodium hypochlorite" in user
    assert "10 % w/w" in user
    assert "water (oxidane)" in user, "the display name and the systematic name, as the agents see"


def test_the_prompt_carries_every_kind_of_substance_datum(m4: tuple) -> None:
    """Classifications, SCL bands, M-factors — the engine reads no more than this."""
    _mixture, substances = m4
    rendered = render_substance("sodium hypochlorite", substances["sodium hypochlorite"])

    assert "skin_corrosion_irritation Category 1B, H314" in rendered
    assert "M-factor for aquatic_acute: M = 10" in rendered
    naoh = render_substance("sodium hydroxide", substances["sodium hydroxide"])
    assert "applies from 5 %" in naoh, "the specific concentration limit bands"


def test_the_prompt_carries_the_acute_toxicity_estimates_and_gaps() -> None:
    """m5's formaldehyde has both, and both change what a classifier should conclude."""
    mixture = load_mixture(Path("eval/mixtures/m5_formalin_37.yaml"))
    substances = snapshot_provider()(mixture)
    rendered = render_substance("formaldehyde", substances["formaldehyde"])

    assert "acute toxicity estimate, oral: 500 mg/kg" in rendered
    assert "acute toxicity estimate, inhalation_gas: 100 ppmV" in rendered


def test_the_prompt_says_nothing_about_the_rule_engines_answer(m4: tuple) -> None:
    """The whole point of a baseline. A hint here would make the comparison worthless."""
    mixture, substances = m4
    whole = " ".join(message["content"] for message in build_messages(mixture, substances, []))

    for leak in ("rule engine", "derivation", "ground truth", "expected", "2.300", "margin"):
        assert leak not in whole.lower(), leak


def test_the_prompt_asks_for_the_mixture_not_the_components() -> None:
    """The distinction the baseline most often gets wrong, so it is stated plainly."""
    assert "Classify the mixture, not the components" in SYSTEM_PROMPT
    assert "Report only what the data supports" in SYSTEM_PROMPT
    assert "{passages}" in USER_TEMPLATE


# ------------------------------------------------------------------------------------------
# Reading the answer
# ------------------------------------------------------------------------------------------


def answer(*codes: str) -> BaselineAnswer:
    """An answer carrying these H-codes."""
    return BaselineAnswer(
        hazards=[
            BaselineHazard(hazard_class="x", category="1", h_code=code, reasoning="because")
            for code in codes
        ]
    )


def test_h_codes_are_deduplicated_and_upper_cased() -> None:
    """One claim about the mixture, however many times it is stated."""
    assert answer("H314", "h314", "H318").h_codes == ["H314", "H318"]


def test_a_case_mangled_code_is_not_counted_as_invented(m4: tuple) -> None:
    """``H361D`` is toluene's ``H361d`` with the suffix shouted, not a hazard made up.

    It is still wrong — no such statement code exists — but calling it a fabrication would
    overstate the result, and this measurement is the one place that must not be flattered.
    """
    _mixture, substances = m4
    assert base_code("H361d") == base_code("H361D")
    assert invented_codes(answer("H361D"), substances, ["H361d"]) == [], (
        "the suffix is part of the code; its case is not"
    )
    assert invented_codes(answer("H272"), substances, ["H314"]) == ["H272"], (
        "nothing in m4 carries an oxidising-liquid classification"
    )


def test_a_code_the_engine_produced_is_not_invented(m4: tuple) -> None:
    """A code the engine derived is grounded even when no component carries it.

    The baseline is not penalised for reaching a conclusion the rules also reach.
    """
    _mixture, substances = m4
    assert invented_codes(answer("H318"), substances, ["H314", "H318"]) == []
    assert "H314" in component_h_codes(substances), "and a component's own codes count too"


def test_numeric_claims_are_reported_beside_the_engines_computation() -> None:
    """Reported, not judged: the two numbers are printed and a reader compares them."""
    claims = numeric_claims(
        BaselineAnswer(
            hazards=[
                BaselineHazard(
                    hazard_class="skin",
                    category="1B",
                    h_code="H314",
                    reasoning="present at 10% which is above the 5% limit",
                )
            ]
        ),
        {"H314": "sum(10%/5% + 1.5%/5%) = 2.300 >= 1"},
    )
    assert claims[0]["numbers"] == "10%, 5%"
    assert claims[0]["engine_computation"].startswith("sum(")


# ------------------------------------------------------------------------------------------
# Rescoring without a key
# ------------------------------------------------------------------------------------------


def test_the_committed_numbers_can_be_rebuilt_from_the_saved_answers() -> None:
    """The reviewer's path: no key, no calls, the same figures as the published report.

    The scoring is a pure function of the model's answers and the frozen ground truth, so if
    this ever disagreed with ``baseline.json`` then one of the two was not produced by the
    code in the tree.
    """
    raw_path = REPORT_DIR / RAW_JSON
    if not raw_path.is_file():  # pragma: no cover - only before the first baseline run
        pytest.skip("eval/reports/baseline_raw.json has not been generated yet")

    report, raw = rescore_from_raw(raw_path)
    published = json.loads((REPORT_DIR / "baseline.json").read_text(encoding="utf-8"))

    assert report.calls == 0, "rescoring calls nothing"
    assert raw, "the saved answers are what it scored"
    assert report.baseline_totals.model_dump() == {
        key: value
        for key, value in published["baseline_totals"].items()
        if key not in {"recall", "precision"}
    }
    assert report.system_totals.matched == published["system_totals"]["matched"]
    assert [result.comparison.ours for result in report.results] == [
        result["comparison"]["ours"] for result in published["results"]
    ]
    assert [result.invented for result in report.results] == [
        result["invented"] for result in published["results"]
    ]


def test_the_system_scores_better_than_the_baseline_on_the_same_inputs() -> None:
    """The claim the project rests on, held as a test rather than asserted in prose.

    Not a tight bound — a model may improve — but a baseline that matched the engine would
    mean the engine had stopped earning its place, and that should fail loudly rather than be
    noticed in a report.
    """
    raw_path = REPORT_DIR / RAW_JSON
    if not raw_path.is_file():  # pragma: no cover - only before the first baseline run
        pytest.skip("eval/reports/baseline_raw.json has not been generated yet")

    report, _raw = rescore_from_raw(raw_path)
    assert report.system_totals.matched >= report.baseline_totals.matched
    assert report.system_totals.extra <= report.baseline_totals.extra


# ------------------------------------------------------------------------------------------
# A run where the calls failed is not a measurement (#22)
# ------------------------------------------------------------------------------------------


def _report_with_errors(errored: int, total: int) -> Any:
    """A baseline report whose first ``errored`` of ``total`` runs carry a ReplayMiss."""
    from sds_agent.evaluation.baseline import (
        BaselineReport,
        BaselineResult,
        RunRecord,
    )
    from sds_agent.evaluation.runner import CodeComparison, Totals

    runs = [
        RunRecord(run=index + 1, error="ReplayMiss: no cached response for BaselineAnswer")
        if index < errored
        else RunRecord(run=index + 1, h_codes=["H225"])
        for index in range(total)
    ]
    return BaselineReport(
        created_at=dt.datetime.now(dt.UTC),
        manifest={
            "provider": "gemini",
            "model": "test-model",
            "llm_mode": "replay",
            "prompt_version": "baseline-v1",
            "runs_per_mixture": total,
            "grounding": "none, index not built",
            "git_commit": "0" * 40,
            "git_dirty": False,
        },
        results=[
            BaselineResult(
                id="m1_ethanol_70",
                expected=["H225"],
                runs=runs,
                comparison=CodeComparison(expected=["H225"], ours=[]),
            )
        ],
        baseline_totals=Totals(mixtures=1, expected=1, ours=1, matched=1),
        system_totals=Totals(mixtures=1, expected=1, ours=1, matched=1),
    )


def test_run_failures_counts_the_calls_that_errored() -> None:
    """The count is over every run of every mixture, with the first reason named."""
    from sds_agent.cli import run_failures

    assert run_failures(_report_with_errors(2, 3)) == (2, 3, "ReplayMiss")
    assert run_failures(_report_with_errors(0, 3)) == (0, 3, "")


def test_a_baseline_where_every_run_failed_writes_nothing_and_exits_non_zero(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Reporting recall 0% for a run that never happened is the bug this prevents.

    Every call failing is not a baseline scoring zero; it is no baseline at all, and the
    report would read as a measurement of the model rather than of an empty cache.
    """
    from sds_agent import cli

    report = _report_with_errors(3, 3)
    monkeypatch.setattr(
        "sds_agent.evaluation.baseline.evaluate_baseline",
        lambda **_: (report, {"schema": "test", "results": []}),
    )

    status = cli.run_baseline(tmp_path, runs=3, mode="replay")

    assert status == cli.EXIT_ERROR
    assert not list(tmp_path.iterdir()), "no report may be written when nothing succeeded"
    error = capsys.readouterr().err
    assert "every one of the 3 baseline run(s) failed (ReplayMiss)" in error
    assert "no report was written" in error
    assert "--from-raw" in error


def test_a_baseline_where_some_runs_failed_reports_the_count(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A partial failure still scores, and says how much of it is missing."""
    from sds_agent import cli

    report = _report_with_errors(1, 3)
    monkeypatch.setattr(
        "sds_agent.evaluation.baseline.evaluate_baseline",
        lambda **_: (report, {"schema": "test", "results": []}),
    )

    status = cli.run_baseline(tmp_path, runs=3, mode="replay")

    assert status == cli.EXIT_OK
    assert (tmp_path / "baseline.json").exists()
    out = capsys.readouterr().out
    assert "1 of 3 run(s) failed (ReplayMiss)" in out
