"""The command line: one mixture file in, a JSON and a Markdown document out."""

import json
from dataclasses import replace
from pathlib import Path

from sds_agent.cli import (
    EXIT_ERROR,
    EXIT_NEEDS_REVIEW,
    EXIT_OK,
    build_parser,
    generate,
    load_mixture,
    main,
)

MIXTURE = Path("eval/mixtures/m1_ethanol_70.yaml")


def test_a_mixture_file_loads_as_graph_input() -> None:
    """The CLI reads the same files ``eval/mixtures/`` holds, with no extra schema."""
    mixture = load_mixture(MIXTURE)
    assert [component.iupac_name for component in mixture.components] == ["ethanol", "oxidane"]


def test_generate_writes_both_files(tmp_path: Path) -> None:
    """``<stem>.json`` and ``<stem>.md`` land in the output folder."""
    results = generate([MIXTURE], tmp_path, quiet=True)
    assert len(results) == 1
    result = results[0]
    assert result["name"] == "m1_ethanol_70"
    assert (tmp_path / "m1_ethanol_70.json").exists()
    assert (tmp_path / "m1_ethanol_70.md").exists()
    payload = json.loads((tmp_path / "m1_ethanol_70.json").read_text(encoding="utf-8"))
    assert payload["status"] == result["status"]
    assert payload["verification"]["failed_checks"] == result["failed_checks"]


def test_the_summary_reports_what_l5_found(tmp_path: Path) -> None:
    """The numbers printed are the report's, not a recount."""
    result = generate([MIXTURE], tmp_path, quiet=True)[0]
    payload = json.loads((tmp_path / "m1_ethanol_70.json").read_text(encoding="utf-8"))
    assert result["data_gaps"] == len(payload["data_gaps"])
    assert result["audit_findings"] == len(payload["verification"]["audit_findings"])


def test_an_approved_document_exits_zero(tmp_path: Path, capsys) -> None:
    """Every deterministic check passed and the auditor raised nothing blocking.

    The line reports the absences beside the verdict: "approved" alone would read as a
    finished safety data sheet, which a template-mode sheet is not.
    """
    results = generate([MIXTURE], tmp_path)
    printed = capsys.readouterr().out
    missing = results[0]["not_determined"]

    assert missing > 0
    assert f"m1_ethanol_70: verification passed, {missing} field(s) not determined" in printed
    assert "m1_ethanol_70: approved" not in printed, "the bare verdict overstates the sheet"
    assert main(["generate", str(MIXTURE), "--out", str(tmp_path), "--quiet"]) == EXIT_OK


def test_a_needs_review_document_exits_two(tmp_path: Path, monkeypatch, capsys) -> None:
    """A status a caller can act on: 2 means a human has to look at the document.

    Template mode currently approves every mixture — the auditor's findings are all advisory —
    so the verdict is substituted here rather than waiting for a sheet that fails on its own.
    """
    import sds_agent.render as render_module

    original = render_module.from_state

    def review_needed(state: object, name: str, **kwargs: object) -> object:
        """The same run, with the verdict a blocking auditor finding would have produced."""
        run = original(state, name, **kwargs)
        return replace(run, compliance=run.compliance.model_copy(update={"status": "needs_review"}))

    monkeypatch.setattr(render_module, "from_state", review_needed)
    code = main(["generate", str(MIXTURE), "--out", str(tmp_path)])

    assert code == EXIT_NEEDS_REVIEW
    assert "m1_ethanol_70: needs_review" in capsys.readouterr().out


def test_a_missing_file_is_an_error_not_a_traceback(tmp_path: Path, capsys) -> None:
    """A typo in a path says so."""
    code = main(["generate", str(tmp_path / "nope.yaml"), "--out", str(tmp_path)])
    assert code == EXIT_ERROR
    assert "no such mixture file" in capsys.readouterr().err


def test_quiet_writes_the_files_and_says_nothing(tmp_path: Path, capsys) -> None:
    """For a script that wants the files and not the commentary."""
    main(["generate", str(MIXTURE), "--out", str(tmp_path), "--quiet"])
    assert capsys.readouterr().out == ""
    assert (tmp_path / "m1_ethanol_70.md").exists()


def test_the_mode_can_be_overridden(tmp_path: Path) -> None:
    """The manifest records what actually produced the prose, or what the caller says."""
    generate([MIXTURE], tmp_path, mode="template (pinned by a test)", quiet=True)
    payload = json.loads((tmp_path / "m1_ethanol_70.json").read_text(encoding="utf-8"))
    assert payload["manifest"]["mode"] == "template (pinned by a test)"


def test_the_parser_defaults_to_an_out_folder() -> None:
    """A caller that gives no folder still gets files somewhere predictable."""
    args = build_parser().parse_args(["generate", str(MIXTURE)])
    assert args.out == Path("out")
    assert args.mixtures == [MIXTURE]


def test_the_summary_separates_blocking_from_advisory_findings(tmp_path: Path, capsys) -> None:
    """The line a user reads says which findings held the document, not just how many."""
    result = generate([MIXTURE], tmp_path)[0]
    assert result["blocking_findings"] == 0
    assert result["advisory_findings"] == result["audit_findings"] > 0
    assert "0 blocking and 9 advisory auditor finding(s)" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------
# A replay miss is a message, not a stack trace (#22)
# ------------------------------------------------------------------------------------------


def test_a_replay_miss_is_one_message_and_a_non_zero_exit(monkeypatch, capsys) -> None:
    """The cache is right to raise; the command line owes the reader a sentence.

    A miss almost always means the inputs differ from the recorded run — usually the
    retrieval index, because the prompts carry the passages it returns — so the message says
    that rather than printing a traceback the reader has to interpret.
    """
    from sds_agent import cli
    from sds_agent.llm.cache import ReplayMiss

    def miss(_: object) -> int:
        raise ReplayMiss(
            "no cached response for HandlingExposureOutput from gemini/test at prompt "
            "version v1. LLM_MODE=replay never calls a provider; run once with "
            "LLM_MODE=cached to record it."
        )

    monkeypatch.setattr(cli, "run_command", miss)

    assert cli.main(["eval"]) == EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "No cached response for HandlingExposureOutput." in captured.err
    assert "including the Purple Book index (see README (d))" in captured.err
    assert "Traceback" not in captured.err


def test_the_replay_miss_message_survives_an_unfamiliar_wording() -> None:
    """If the cache's wording changes, the guidance still prints."""
    from sds_agent.cli import replay_miss_message
    from sds_agent.llm.cache import ReplayMiss

    message = replay_miss_message(ReplayMiss("something else entirely"))
    assert "No cached response for a request." in message
    assert "something else entirely" in message
