"""The two report files: written, machine-readable, and saying what the run was.

Driven with a stub runner over one temporary mixture, so the shape of the reports is tested
without six documents. The real six-mixture run is
``tests/integration/test_eval_runner.py``.
"""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from sds_agent.evaluation import (
    RESULTS_JSON,
    RESULTS_MD,
    results_json,
    run_eval,
    sds_eval_markdown,
    summarise,
    write_report,
)
from sds_agent.evaluation.report_markdown import write_report as write
from sds_agent.graph import final_state

M3 = "m3_hydrochloric_acid_10"


@pytest.fixture
def one_mixture(tmp_path: Path) -> dict[str, Path]:
    """A mixture directory and a ground truth directory holding m3 alone.

    m3 because it is two components, classifies to three hazards, and has one known mismatch
    (H290), so a report built from it has something in every section.
    """
    mixtures = tmp_path / "mixtures"
    truths = tmp_path / "ground_truth"
    mixtures.mkdir()
    truths.mkdir()
    for directory, source in ((mixtures, "eval/mixtures"), (truths, "eval/ground_truth")):
        (directory / f"{M3}.yaml").write_text(
            Path(f"{source}/{M3}.yaml").read_text(encoding="utf-8"), encoding="utf-8"
        )
    return {"mixtures": mixtures, "truths": truths, "out": tmp_path / "reports"}


@pytest.fixture
def report(one_mixture: dict[str, Path]) -> Any:
    """One evaluation over that single mixture, with the committed categories."""
    return run_eval(
        mixture_dir=one_mixture["mixtures"],
        ground_truth_dir=one_mixture["truths"],
        runner=final_state,
    )


def test_both_report_files_are_written(report: Any, one_mixture: dict[str, Path]) -> None:
    """The command's whole output is these two files."""
    written = write_report(report, one_mixture["out"])

    assert written["json"].name == RESULTS_JSON
    assert written["markdown"].name == RESULTS_MD
    assert written["json"].is_file() and written["markdown"].is_file()
    assert json.loads(written["json"].read_text(encoding="utf-8"))["schema"] == (
        "sds-agent/eval-results/v1"
    )
    assert written["markdown"].read_text(encoding="utf-8").startswith("# Evaluation — ")


def test_the_json_carries_the_manifest_of_a_real_run(report: Any) -> None:
    """A number with no provenance cannot be reproduced, so the manifest is part of the file."""
    manifest = results_json(report)["manifest"]

    assert manifest["mode"] == "template", "no key is configured in the test environment"
    assert manifest["grounding"], "the grounding state is recorded either way"
    assert manifest["rule_pack"] == "un-ghs-rev11-clp-aligned"
    assert manifest["llm_mode"] in {"live", "cached", "replay"}
    versions = manifest["data_versions"]
    assert versions["annex_vi"].startswith("ATP 23")
    assert versions["ghs"].startswith("UN GHS Rev. 11")
    assert versions["substance_snapshot_id"].startswith("substances.json@")
    assert versions["git_dirty"] in (True, False, None)


def test_the_json_spells_out_the_derived_figures(report: Any) -> None:
    """So the Markdown and the JSON cannot disagree about one run."""
    payload = results_json(report)

    assert payload["totals"]["recall"] == report.totals.recall
    assert payload["mismatches"]["by_category"] == report.mismatches.by_category
    assert payload["mismatches"]["uncategorised_count"] == len(report.mismatches.uncategorised)
    assert payload["mismatches"]["unreviewed_count"] == len(report.mismatches.unreviewed)
    first = payload["results"][0]
    assert first["fields_total"] > first["fields_filled"] > 0


def test_the_markdown_leads_with_the_categories_not_the_recall(report: Any) -> None:
    """The headline is what the misses are, not one number that hides them."""
    text = sds_eval_markdown(report)
    assert text.index("## Why the misses happen") < text.index("## Classification")
    assert "| Category | Count | What it means |" in text
    assert "recall" in text


def test_the_markdown_keeps_the_separate_things_separate(report: Any) -> None:
    """P-statements and completeness are reported, and reported apart from the result."""
    text = sds_eval_markdown(report)
    assert "## Precautionary statements (reported, not scored)" in text
    assert "## Section completeness (reported separately)" in text
    assert "## Verification" in text
    assert "## Extra case — a component the resolver does not know" in text


def test_the_markdown_names_the_known_mismatch_with_its_evidence(report: Any) -> None:
    """m3's H290 is the one mismatch this mixture has, and the report explains it."""
    text = sds_eval_markdown(report)
    assert "| m3_hydrochloric_acid_10 | H290 | missing | Data gap |" in text
    assert "2.16.2" in text, "the provision that makes it test-only is quoted as evidence"
    assert "### Evidence" in text


def test_an_uncategorised_mismatch_is_announced_in_the_markdown(
    one_mixture: dict[str, Path], tmp_path: Path
) -> None:
    """A reader must not have to count the table to find out something is unexplained."""
    empty = tmp_path / "none.yaml"
    empty.write_text("entries: []\n", encoding="utf-8")
    report = run_eval(
        mixture_dir=one_mixture["mixtures"],
        ground_truth_dir=one_mixture["truths"],
        categories_path=empty,
        runner=final_state,
    )

    text = sds_eval_markdown(report)
    assert "**Uncategorised**" in text
    assert "mismatch(es) are uncategorised" in text


def test_a_stale_entry_is_announced_in_the_markdown(
    one_mixture: dict[str, Path], tmp_path: Path
) -> None:
    """An explanation of something that no longer happens is misinformation if left silent."""
    catalogue = tmp_path / "stale.yaml"
    catalogue.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {
                        "mixture": M3,
                        "h_code": "H224",
                        "direction": "missing",
                        "category": "engine_error",
                        "reason": "an explanation of a mismatch that does not happen any more",
                        "evidence": ["kept only to exercise the stale path"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report = run_eval(
        mixture_dir=one_mixture["mixtures"],
        ground_truth_dir=one_mixture["truths"],
        categories_path=catalogue,
        runner=final_state,
    )

    assert report.mismatches.stale_entries
    text = sds_eval_markdown(report)
    assert "**Stale entries**" in text
    assert "H224" in text


def test_the_terminal_line_says_the_result_and_the_categories(report: Any) -> None:
    """What a reader sees without opening a file."""
    line = summarise(report)
    assert "H-codes matched" in line
    assert "recall" in line
    assert "data_gap: 1" in line


def test_write_report_creates_the_directory(report: Any, tmp_path: Path) -> None:
    """A fresh checkout has no eval/reports, and the command should not need one made."""
    target = tmp_path / "deep" / "nested"
    written = write(report, target)
    assert written["json"].is_file()
