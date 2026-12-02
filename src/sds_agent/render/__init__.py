"""Assembly: one finished run, written out as JSON and as PDF-ready Markdown."""

from pathlib import Path

from sds_agent.render.document import (
    ANNEX_VI_VERSION,
    GHS_VERSION,
    NO_GROUNDING,
    TEMPLATE_MODE,
    UNKNOWN_COMMIT,
    RenderedRun,
    derivation_rows,
    from_state,
    git_commit,
    git_dirty,
    not_determined_fields,
)
from sds_agent.render.json_output import dumps, sds_json, verification_report
from sds_agent.render.markdown import SECTION_TITLES, Footnotes, sds_markdown


def write_run(run: RenderedRun, out_dir: Path | str) -> dict[str, Path]:
    """Write ``<name>.json`` and ``<name>.md`` into one folder, returning both paths."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"json": directory / f"{run.name}.json", "markdown": directory / f"{run.name}.md"}
    paths["json"].write_text(dumps(run), encoding="utf-8")
    paths["markdown"].write_text(sds_markdown(run), encoding="utf-8")
    return paths


__all__ = [
    "ANNEX_VI_VERSION",
    "GHS_VERSION",
    "NO_GROUNDING",
    "SECTION_TITLES",
    "TEMPLATE_MODE",
    "UNKNOWN_COMMIT",
    "Footnotes",
    "RenderedRun",
    "derivation_rows",
    "dumps",
    "from_state",
    "git_commit",
    "git_dirty",
    "not_determined_fields",
    "sds_json",
    "sds_markdown",
    "verification_report",
    "write_run",
]
