"""What the renderers are given: one finished run, gathered in one place.

Both renderers read the same object, so the JSON and the Markdown cannot disagree about what
the run produced. Assembling it is also where the run manifest is built — the two things a
reviewer needs to reproduce a document are what went in (the input digest, the data versions,
the commit) and what wrote it (the mode and the models), and neither is derivable from the
sections afterwards.
"""

import datetime as dt
import subprocess
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from sds_agent.models import (
    DataGap,
    MixtureClassification,
    NotDetermined,
    PropertyValue,
    SafetyDataSheet,
    VerificationIssue,
)
from sds_agent.verification.compliance import FinalComplianceReport

ANNEX_VI_VERSION = "ATP 23 (Commission Delegated Regulation (EU) 2025/1222 of 20 June 2025)"
"""The EU CLP Annex VI revision the curated substance data was built from."""

GHS_VERSION = "UN GHS Rev. 11 (2025)"
"""The edition of the Purple Book the rule pack implements and citations point into."""

TEMPLATE_MODE = "template"
"""The mode recorded when no model wrote anything; see ``docs/PROGRESS.md``."""

NO_GROUNDING = "none, not recorded"
"""What the manifest says when a run did not record its grounding state.

Never produced by the graph, which always records one. It is the default for a ``RenderedRun``
assembled by hand, and it says that the question was not answered rather than answering it.
"""

UNKNOWN_COMMIT = "unavailable"
"""What the manifest records when the working tree is not a git checkout."""


def _git(repo: str | None, *arguments: str) -> tuple[int, str]:
    """One git command's exit status and stripped output, or a non-zero status."""
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repo or Path.cwd(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    return completed.returncode, completed.stdout.strip()


@lru_cache(maxsize=1)
def git_dirty(repo: str | None = None) -> bool | None:
    """Whether the working tree had uncommitted changes when the run started.

    The commit alone does not identify the code that ran: a document generated from an edited
    working tree is not reproducible from that commit, and a reviewer reading the manifest has
    no way to tell. ``None`` means the question could not be answered — there is no checkout —
    which is different from "clean" and is recorded as such.
    """
    status, output = _git(repo, "status", "--porcelain")
    if status != 0:
        return None
    return bool(output)


@lru_cache(maxsize=1)
def git_commit(repo: str | None = None) -> str:
    """The commit the code was run from, or ``unavailable``.

    Part of the manifest because the rule engine is code: a classification is only
    reproducible if the reader knows which engine produced it.
    """
    status, sha = _git(repo, "rev-parse", "HEAD")
    return sha if status == 0 and sha else UNKNOWN_COMMIT


def not_determined_fields(sds: SafetyDataSheet) -> dict[int, list[str]]:
    """Every field of the document that states an absence, by section.

    Deliberately not ``verification.checks.undetermined_fields``, which the auditor uses to
    decide whether a section is worth a completeness finding and so looks only at a section's
    own fields. This one goes into lists as well, because that is where most of the absences
    are: Section 9's seventeen properties each say why they have no value, and a reader
    counting what is missing from the sheet would count every one of them.
    """
    found: dict[int, list[str]] = {}
    for number in range(1, 17):
        for name, value in _fields_of(sds.section(number)).items():
            found.setdefault(number, []).extend(_absent_in(name, value))
    return {number: names for number, names in found.items() if names}


def _fields_of(section: Any) -> dict[str, Any]:
    """One section's fields, by name."""
    return {name: getattr(section, name) for name in type(section).model_fields}


def _absent_in(name: str, value: Any) -> list[str]:
    """The names of the absences inside one field, however it is shaped."""
    if isinstance(value, NotDetermined):
        return [name]
    if isinstance(value, PropertyValue):
        return [f"{name}:{value.name}"] if value.not_determined_reason else []
    if isinstance(value, list):
        return [
            absent
            for index, item in enumerate(value)
            for absent in _absent_in(f"{name}[{index}]", item)
        ]
    return []


@dataclass
class RenderedRun:
    """One finished run, everything a renderer needs and nothing it does not."""

    name: str
    """The slug the output files are named after, usually the mixture file's stem."""

    product_name: str
    sds: SafetyDataSheet
    classification: MixtureClassification
    compliance: FinalComplianceReport
    issues: list[VerificationIssue] = field(default_factory=list)
    """Every L0 to L4 finding, as the document carries them."""

    resolver_gaps: list[DataGap] = field(default_factory=list)
    mode: str = TEMPLATE_MODE
    models: dict[str, str] = field(default_factory=dict)
    grounding: str = NO_GROUNDING
    """What grounded the prose: the Purple Book index, or why there was none."""

    retries: dict[str, int] = field(default_factory=dict)
    """How many times each agent was sent back, by agent name.

    A sheet produced first time and one produced on an agent's third attempt are different
    objects, and only the first was ever visible: the retry counts lived in the graph state and
    reached neither output, so a reader could not tell that a section had been rejected twice
    before it was accepted. Empty means every agent was accepted on its first attempt.
    """

    prose_fallback: str = ""
    """Why this run's prose is not what the deployment was configured to produce.

    Set only when a run was produced by the automatic templated re-run after the LLM path
    failed. The models map cannot say this on its own: a re-run has no LLM client at all, so
    every entry in it reads ``template`` — exactly as it would on a server that was never
    given a key. The two are different facts about a sheet and this is what tells them apart.
    """

    run_id: str = ""
    created_at: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.UTC))
    commit: str = ""
    dirty: bool | None = None

    def __post_init__(self) -> None:
        """Fill the fields that identify this particular run."""
        self.run_id = self.run_id or str(uuid.uuid4())
        self.commit = self.commit or git_commit()
        if self.dirty is None:
            self.dirty = git_dirty()

    @property
    def status(self) -> str:
        """The L5 verdict."""
        return self.compliance.status

    @property
    def not_determined(self) -> dict[int, list[str]]:
        """Which fields of the document state an absence, by section."""
        return not_determined_fields(self.sds)

    @property
    def not_determined_count(self) -> int:
        """How many fields of the document have no value.

        Reported beside the verdict because the two answer different questions. The checks
        passing means nothing in the sheet is wrong; it does not mean the sheet is finished,
        and a document that is mostly stated absences must not read as a complete SDS because
        its verification came back clean.
        """
        return sum(len(names) for names in self.not_determined.values())

    def manifest(self) -> dict[str, Any]:
        """The run manifest, in a fixed key order."""
        sheet_manifest = self.sds.manifest
        return {
            "run_id": self.run_id,
            "created_at": self.created_at.isoformat(),
            "mode": self.mode,
            "models": dict(sorted(self.models.items())),
            # Present only when there is something to say. An ordinary run's manifest is
            # unchanged by this feature, which is what keeps every recorded output — the
            # committed examples and the replay evaluation's own JSON — byte-identical.
            **({"prose": self.prose_fallback} if self.prose_fallback else {}),
            "grounding": self.grounding,
            "retries": dict(sorted(self.retries.items())),
            "prompt_versions": dict(sorted(sheet_manifest.prompt_versions.items())),
            "rule_pack": sheet_manifest.rule_pack,
            "input_sha256": sheet_manifest.input_sha256,
            "substance_snapshot_id": sheet_manifest.substance_snapshot_id,
            "data_versions": {
                "annex_vi": ANNEX_VI_VERSION,
                "ghs": GHS_VERSION,
                "git_commit": self.commit,
                "git_dirty": self.dirty,
            },
        }

    def derivations(self) -> list[dict[str, Any]]:
        """Every hazard's derivation, flattened for Appendix A and for the JSON."""
        return derivation_rows(self.classification)

    def data_gaps(self) -> list[dict[str, Any]]:
        """Every data gap, the rule engine's and the resolver's, as L5 collected them."""
        engine = {(gap.field, gap.component, gap.impact) for gap in self.classification.data_gaps}
        rows = []
        for gap in self.compliance.data_gaps:
            key = (gap.field, gap.component, gap.impact)
            rows.append(
                {
                    **gap.model_dump(mode="json"),
                    "raised_by": "rule_engine" if key in engine else "resolver",
                }
            )
        return rows


def derivation_rows(classification: MixtureClassification) -> list[dict[str, Any]]:
    """Every hazard's derivation, flattened.

    A module function rather than only a method on the run, because the API's classify
    endpoint has a classification and no finished document, and the rows a what-if slider
    reads must be the same rows the JSON output carries.
    """
    rows: list[dict[str, Any]] = []
    for hazard in classification.hazards:
        derivation = hazard.derivation
        rows.append(
            {
                "h_code": hazard.h_code,
                "hazard_class": hazard.hazard_class.value,
                "category": hazard.category,
                "confidence": hazard.confidence,
                "rule_id": derivation.rule_id,
                "inputs": [item.model_dump(mode="json") for item in derivation.inputs],
                "computation": derivation.computation,
                "citation": derivation.citation,
                "margin_pct": derivation.margin_pct,
                "margin_unit": derivation.margin_unit,
            }
        )
    return rows


def from_state(state: Any, name: str, *, mode: str | None = None, **extra: Any) -> RenderedRun:
    """A ``RenderedRun`` from a finished graph state.

    The state is the whole of what a run produced — the document, the classification, the L5
    report, the issues and the resolved records — so nothing has to be recomputed here.
    """
    from sds_agent.graph.nodes import resolver_gaps

    if state.sds is None or state.classification is None:
        raise ValueError("the run did not finish: there is no document to render")
    if state.final_compliance is None:
        raise ValueError("the run has no L5 compliance report; the supervisor did not run")

    models = dict(state.sds.manifest.models)
    inferred = TEMPLATE_MODE if set(models.values()) <= {TEMPLATE_MODE} else "llm"
    return RenderedRun(
        name=name,
        product_name=_product_name(state),
        sds=state.sds,
        classification=state.classification,
        compliance=state.final_compliance,
        issues=list(state.sds.compliance.issues),
        resolver_gaps=resolver_gaps(state.substances),
        mode=mode or inferred,
        models=models,
        grounding=getattr(state, "grounding", "") or NO_GROUNDING,
        retries={
            name: count for name, count in getattr(state, "retry_counts", {}).items() if count
        },
        **extra,
    )


def _product_name(state: Any) -> str:
    """What the sheet calls the product, from Section 1 rather than invented here."""
    identifier = state.sds.section_1.product_identifier
    text = getattr(identifier, "text", "")
    if text:
        return str(text)
    named = [component.display_name or component.iupac_name for component in state.input.components]
    return f"Mixture of {', '.join(named)}"
