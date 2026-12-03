"""The command line: generate a safety data sheet from a mixture file, or serve the API.

::

    uv run python -m sds_agent generate eval/mixtures/m1_ethanol_70.yaml --out examples
    uv run python -m sds_agent generate eval/mixtures/*.yaml --out examples
    uv run sds-agent serve --port 8000
    uv run sds-agent eval
    uv run sds-agent faults
    uv run sds-agent baseline
    uv run sds-agent ui

Each input produces ``<stem>.json`` and ``<stem>.md`` in the output folder. The exit status is
0 when every document was approved, 2 when any came back ``needs_review`` — a deterministic
check failed, a section still needs a human, or the auditor raised something it marked
blocking — and 1 when an input could not be read.
"""

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from sds_agent.llm.cache import ReplayMiss
from sds_agent.llm.client import LLMError
from sds_agent.models import Component, MixtureInput

EVAL_REPORT_DIR = Path("eval/reports")
"""Where the evaluation writes its two report files. Committed, unlike run output."""

BASELINE_RUNS = 3
"""How many times the baseline classifies each mixture. Three is enough to see drift."""

EVAL_FAULTS = Path("eval/faults.yaml")
"""The committed fault declarations, with the layer each was expected to be caught at."""

EVAL_CATEGORIES = Path("eval/mismatch_categories.yaml")
"""The committed explanation of every known mismatch. The runner never guesses one."""

DEFAULT_HOST = "127.0.0.1"
"""Loopback, not ``0.0.0.0``. The API has no authentication, so it is not put on a network
by default; a caller that wants it exposed has to say so."""

DEFAULT_PORT = 8000

DEFAULT_UI_PORT = 8501
"""Streamlit's own default, kept so the UI and the API never collide on a port."""

DEFAULT_API_URL = "http://127.0.0.1:8000"
"""Where the UI looks for the API when nothing says otherwise."""

EXIT_OK = 0
EXIT_NEEDS_REVIEW = 2
EXIT_ERROR = 1


def load_mixture(path: Path) -> MixtureInput:
    """One mixture file as graph input.

    The same two keys ``eval/mixtures/`` uses: a list of components, each with an IUPAC name,
    an optional concentration and an optional display name.
    """
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    components = payload.get("components")
    if not components:
        raise ValueError(f"{path}: no 'components' key, or it is empty")
    return MixtureInput(components=[Component(**component) for component in components])


def generate(
    paths: Sequence[Path], out_dir: Path, *, mode: str | None = None, quiet: bool = False
) -> list[dict[str, Any]]:
    """Generate one document per mixture file, writing JSON and Markdown for each."""
    from sds_agent.graph import final_state
    from sds_agent.render import from_state, write_run

    results: list[dict[str, Any]] = []
    for path in paths:
        mixture = load_mixture(path)
        state = final_state(mixture)
        run = from_state(state, path.stem, mode=mode)
        written = write_run(run, out_dir)
        report = run.compliance
        results.append(
            {
                "name": run.name,
                "status": run.status,
                "failed_checks": report.failed_check_ids,
                "needs_review_sections": sorted(report.needs_review_sections),
                "not_determined": run.not_determined_count,
                "unidentified_components": list(report.unidentified_components),
                "components_without_concentration": list(report.components_without_concentration),
                "components_without_hazard_data": list(report.components_without_hazard_data),
                "grounding": run.grounding,
                "data_gaps": len(report.data_gaps),
                "audit_findings": len(report.audit_findings),
                "blocking_findings": len(report.blocking_audit_findings),
                "advisory_findings": len(report.advisory_audit_findings),
                "paths": written,
            }
        )
        if not quiet:
            print(
                f"{run.name}: {_headline(run)} — "
                f"{len(report.failed_checks)} failed check(s), "
                f"{len(report.blocking_audit_findings)} blocking and "
                f"{len(report.advisory_audit_findings)} advisory auditor finding(s), "
                f"{len(report.data_gaps)} data gap(s), "
                f"grounding: {run.grounding}"
                + _component_notes(report)
                + f" -> {written['json']}, {written['markdown']}"
            )
    return results


def _component_notes(report: Any) -> str:
    """The components that counted for nothing, named on the line a user reads."""
    parts = [
        (f"unidentified: {', '.join(report.unidentified_components)}"),
        (f"no concentration: {', '.join(report.components_without_concentration)}"),
        (f"no hazard data: {', '.join(report.components_without_hazard_data)}"),
    ]
    present = [
        part
        for part, names in zip(
            parts,
            (
                report.unidentified_components,
                report.components_without_concentration,
                report.components_without_hazard_data,
            ),
            strict=True,
        )
        if names
    ]
    return "".join(f", {part}" for part in present)


def _headline(run: Any) -> str:
    """How one run's verdict is reported on the terminal.

    "approved" on its own would overstate it: the status says every check passed, and a sheet
    can pass every check while most of its fields are still stated absences. The count goes
    beside the verdict so the two are never read as one claim.
    """
    if run.status != "approved":
        return str(run.status)
    missing = run.not_determined_count
    if missing == 0:
        return "verification passed"
    return f"verification passed, {missing} field(s) not determined"


def serve(host: str, port: int, *, reload: bool = False) -> int:
    """Run the HTTP API until interrupted.

    Equivalent to ``uv run uvicorn sds_agent.api:create_app --factory --port <port>``, which
    is what to use when a process manager wants the uvicorn command itself. The app is built
    through the factory either way, so the provider configuration is checked once at start-up.
    """
    import uvicorn

    uvicorn.run(
        "sds_agent.api:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )
    return EXIT_OK


def evaluate(out_dir: Path, *, categories: Path, quiet: bool = False) -> int:
    """Run the evaluation and write both reports.

    The exit status is 2 when an extra case failed or a mismatch is uncategorised — both mean
    the report cannot be read at face value — and 0 otherwise. A missing or extra H-code does
    not fail the command: that is the measurement, not an error.
    """
    from sds_agent.evaluation import run_eval, summarise, write_report

    report = run_eval(categories_path=categories)
    written = write_report(report, out_dir)
    if not quiet:
        print(summarise(report))
        print(f"-> {written['json']}, {written['markdown']}")
    uncategorised = len(report.mismatches.uncategorised)
    failed_cases = [case for case in report.extra_cases if not case.passed]
    return EXIT_NEEDS_REVIEW if uncategorised or failed_cases else EXIT_OK


def run_baseline(
    out_dir: Path,
    *,
    runs: int,
    mode: str | None,
    quiet: bool = False,
    from_raw: Path | None = None,
) -> int:
    """Run the LLM-only baseline and write its reports.

    ``--mode live`` is the honest default for the repeat runs: three identical prompts share
    one cache key, so a cached repeat would answer from the first call and consistency would
    look perfect whatever the model does.

    ``--from-raw`` rescores the saved answers and makes no calls at all, which is how a
    reviewer with no key reproduces the numbers — and how a correction to the analysis is
    applied without paying for the answers again.
    """
    from sds_agent.config import Settings
    from sds_agent.evaluation.baseline import (
        evaluate_baseline,
        rescore_from_raw,
        summarise_baseline,
        write_baseline,
    )

    if from_raw:
        report, raw = rescore_from_raw(Path(from_raw))
    else:
        settings = Settings(LLM_MODE=mode) if mode else Settings()
        report, raw = evaluate_baseline(runs=runs, settings=settings)

    errored, total, first_error = run_failures(report)
    if total and errored == total:
        print(baseline_all_failed_message(total, first_error), file=sys.stderr)
        return EXIT_ERROR

    written = write_baseline(report, raw, out_dir)
    if not quiet:
        print(summarise_baseline(report))
        if errored:
            print(
                f"warning: {errored} of {total} run(s) failed ({first_error}); "
                "the totals above are scored from the rest"
            )
        print(f"-> {written['json']}, {written['markdown']}, {written['raw']}")
    return EXIT_OK


def run_failures(report: Any) -> tuple[int, int, str]:
    """How many of a baseline report's calls failed, out of how many, and the first reason.

    The reason is the exception's class name alone. A report with one ``ReplayMiss`` in it and
    a report with eighteen are different kinds of thing, and the count is what says which.
    """
    records = [record for result in report.results for record in result.runs]
    failed = [record for record in records if record.error]
    first = failed[0].error.split(":", 1)[0].strip() if failed else ""
    return len(failed), len(records), first


def baseline_all_failed_message(total: int, first_error: str) -> str:
    """What to say when not one baseline call returned an answer.

    Writing the report anyway was the bug: every run failing scores as 0 of 32 matched, and
    ``recall 0%`` beside the system's 69 % reads as a measurement of the model rather than of
    a cache that holds nothing for it. Nothing is written, and the exit status is non-zero.
    """
    detail = f" ({first_error})" if first_error else ""
    lines = [
        f"every one of the {total} baseline run(s) failed{detail}; no report was written.",
        "A report built from nothing would print recall 0%, which reads as a result.",
    ]
    if first_error == "ReplayMiss":
        lines.append(
            "The committed cache at eval/llm_cache holds the section agents' responses, not "
            "the baseline's. Rescore the recorded answers instead:"
        )
        lines.append("  uv run sds-agent baseline --from-raw eval/reports/baseline_raw.json")
    return "\n".join(lines)


def launch_ui(host: str, port: int, *, api: str) -> int:
    """Run the Streamlit UI, pointed at an API that must already be running.

    Two processes on purpose: the UI holds no state the server does not, so it can be
    restarted, reloaded or closed without touching a run. The API URL goes in the environment
    because that is the only configuration Streamlit passes through cleanly.
    """
    import os
    import sys
    from importlib.util import find_spec

    from streamlit.web import cli as streamlit_cli

    from sds_agent.ui.client import API_ENV_VAR

    spec = find_spec("sds_agent.ui.app")
    if spec is None or spec.origin is None:  # pragma: no cover - the package is installed
        print("cannot find the UI module sds_agent.ui.app", file=sys.stderr)
        return EXIT_ERROR

    os.environ[API_ENV_VAR] = api
    print(f"UI on http://{host}:{port} — open it in a browser. API: {api}")
    sys.argv = [
        "streamlit",
        "run",
        spec.origin,
        "--server.address",
        host,
        "--server.port",
        str(port),
        "--browser.gatherUsageStats",
        "false",
        # Headless, and not for want of a browser: Streamlit's first run otherwise stops at
        # an interactive prompt asking for an email address, which hangs a command launched
        # from a script. The URL is printed above instead, and nothing is written into the
        # user's home directory to suppress the prompt.
        "--server.headless",
        "true",
    ]
    streamlit_cli.main()
    return EXIT_OK


def inject_faults(out_dir: Path, *, faults: Path, quiet: bool = False) -> int:
    """Inject every declared fault into finished documents and report what was caught.

    The exit status is 0 whatever the catch rate: a miss is a measurement, not a failure of the
    command. Only a fault that could not be applied at all is an error.
    """
    from sds_agent.evaluation import run_fault_injection, summarise_faults, write_fault_report

    report = run_fault_injection(faults_path=faults)
    written = write_fault_report(report, out_dir)
    if not quiet:
        print(summarise_faults(report))
        print(f"-> {written['json']}, {written['markdown']}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """The argument parser, so a test can read the interface without running it."""
    parser = argparse.ArgumentParser(
        prog="sds-agent",
        description="Generate GHS-compliant safety data sheets for chemical mixtures.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    generate_parser = subcommands.add_parser(
        "generate", help="generate an SDS from one or more mixture files"
    )
    generate_parser.add_argument(
        "mixtures", nargs="+", type=Path, help="mixture YAML files, as in eval/mixtures/"
    )
    generate_parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=Path("out"),
        help="folder to write <name>.json and <name>.md into (default: out)",
    )
    generate_parser.add_argument(
        "--mode",
        default=None,
        help="what to record as the run mode; inferred from the models used when omitted",
    )
    generate_parser.add_argument(
        "--quiet", "-q", action="store_true", help="write the files and print nothing"
    )

    serve_parser = subcommands.add_parser("serve", help="run the HTTP API and the SSE stream")
    serve_parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"interface to bind (default: {DEFAULT_HOST})"
    )
    serve_parser.add_argument(
        "--port", "-p", type=int, default=DEFAULT_PORT, help=f"port (default: {DEFAULT_PORT})"
    )
    serve_parser.add_argument(
        "--reload", action="store_true", help="restart on source changes, for development"
    )

    eval_parser = subcommands.add_parser(
        "eval", help="run the six evaluation mixtures against the frozen ground truth"
    )
    eval_parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=EVAL_REPORT_DIR,
        help=f"folder to write the reports into (default: {EVAL_REPORT_DIR})",
    )
    eval_parser.add_argument(
        "--categories",
        type=Path,
        default=EVAL_CATEGORIES,
        help=f"the committed mismatch categorisation (default: {EVAL_CATEGORIES})",
    )
    eval_parser.add_argument(
        "--quiet", "-q", action="store_true", help="write the reports and print nothing"
    )

    faults_parser = subcommands.add_parser(
        "faults", help="inject faults into finished documents and measure what is caught"
    )
    faults_parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=EVAL_REPORT_DIR,
        help=f"folder to write the reports into (default: {EVAL_REPORT_DIR})",
    )
    faults_parser.add_argument(
        "--faults",
        type=Path,
        default=EVAL_FAULTS,
        help=f"the committed fault declarations (default: {EVAL_FAULTS})",
    )
    faults_parser.add_argument(
        "--quiet", "-q", action="store_true", help="write the reports and print nothing"
    )

    baseline_parser = subcommands.add_parser(
        "baseline", help="classify the six mixtures with the model alone, and score it"
    )
    baseline_parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=EVAL_REPORT_DIR,
        help=f"folder to write the reports into (default: {EVAL_REPORT_DIR})",
    )
    baseline_parser.add_argument(
        "--runs",
        type=int,
        default=BASELINE_RUNS,
        help=f"classifications per mixture, to measure consistency (default: {BASELINE_RUNS})",
    )
    baseline_parser.add_argument(
        "--mode",
        choices=("live", "cached", "replay"),
        default="live",
        help="cache mode; live by default so repeat runs are real calls",
    )
    baseline_parser.add_argument(
        "--from-raw",
        type=Path,
        default=None,
        help="rescore the saved answers (eval/reports/baseline_raw.json) and make no calls",
    )
    baseline_parser.add_argument(
        "--quiet", "-q", action="store_true", help="write the reports and print nothing"
    )

    ui_parser = subcommands.add_parser("ui", help="run the Streamlit UI over a running API")
    ui_parser.add_argument(
        "--api",
        default=DEFAULT_API_URL,
        help=f"where the API is (default: {DEFAULT_API_URL}); start it with `sds-agent serve`",
    )
    ui_parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"interface to bind (default: {DEFAULT_HOST})"
    )
    ui_parser.add_argument(
        "--port", "-p", type=int, default=DEFAULT_UI_PORT, help=f"port (default: {DEFAULT_UI_PORT})"
    )
    return parser


SCHEMA_IN_MISS = re.compile(r"no cached response for (\w+)")
"""The schema name inside a ``ReplayMiss`` message, which is the agent output that was asked
for. The message is built in ``llm.client``; if its wording changes this falls back to the
whole message, which is still readable."""


def replay_miss_message(miss: ReplayMiss) -> str:
    """One line a reader can act on, in place of a traceback.

    A replay miss is not a crash: it is the cache saying it was asked a question it never
    recorded, which almost always means the inputs differ from the recorded run. The usual
    difference is the retrieval index, because the prompts carry the passages it returns.
    """
    found = SCHEMA_IN_MISS.search(str(miss))
    what = found.group(1) if found else "a request"
    return (
        f"No cached response for {what}. Replay needs the same inputs as the recorded run, "
        "including the Purple Book index (see README (d)).\n"
        f"  {miss}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit status.

    ``ReplayMiss`` is caught here and nowhere else: the cache raising it is correct — replay
    must fail rather than call out — and what the command line owes the reader is a sentence
    instead of a stack trace.

    An ``LLMError`` is caught for the same reason and shown **in full**. The hosted demo
    answers a failed LLM path with a templated re-run, and the command line deliberately does
    not: whoever is running this locally is the person who can fix it, and a provider refusal
    turned into a sheet that looks fine is a refusal nobody discovers. So the real message is
    printed and the exit status is non-zero. Nothing broader is caught — a ``TypeError`` from
    our own code still reaches the reader as a traceback, which is where a bug belongs.
    """
    try:
        return run_command(argv)
    except ReplayMiss as miss:
        print(replay_miss_message(miss), file=sys.stderr)
        return EXIT_ERROR
    except LLMError as error:
        print(f"the LLM call failed: {error}", file=sys.stderr)
        return EXIT_ERROR


def run_command(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run the command they name."""
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        return serve(args.host, args.port, reload=args.reload)
    if args.command == "eval":
        return evaluate(args.out, categories=args.categories, quiet=args.quiet)
    if args.command == "faults":
        return inject_faults(args.out, faults=args.faults, quiet=args.quiet)
    if args.command == "baseline":
        return run_baseline(
            args.out,
            runs=args.runs,
            mode=args.mode,
            quiet=args.quiet,
            from_raw=args.from_raw,
        )
    if args.command == "ui":
        return launch_ui(args.host, args.port, api=args.api)
    if args.command != "generate":  # pragma: no cover - argparse rejects anything else
        return EXIT_ERROR

    missing = [path for path in args.mixtures if not path.is_file()]
    if missing:
        print(f"no such mixture file: {', '.join(str(path) for path in missing)}", file=sys.stderr)
        return EXIT_ERROR

    results = generate(args.mixtures, args.out, mode=args.mode, quiet=args.quiet)
    return (
        EXIT_NEEDS_REVIEW if any(result["status"] != "approved" for result in results) else EXIT_OK
    )


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
