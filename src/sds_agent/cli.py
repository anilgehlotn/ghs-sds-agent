"""The command line: generate a safety data sheet from a mixture file.

::

    uv run python -m sds_agent generate eval/mixtures/m1_ethanol_70.yaml --out examples
    uv run python -m sds_agent generate eval/mixtures/*.yaml --out examples

Each input produces ``<stem>.json`` and ``<stem>.md`` in the output folder. The exit status is
0 when every document was approved, 2 when any came back ``needs_review`` — a deterministic
check failed, a section still needs a human, or the auditor raised something it marked
blocking — and 1 when an input could not be read.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from sds_agent.models import Component, MixtureInput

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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit status."""
    args = build_parser().parse_args(argv)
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
