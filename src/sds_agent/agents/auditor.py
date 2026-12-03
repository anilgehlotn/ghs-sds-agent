"""L4: an independent read of the finished draft.

The auditor sees the assembled document and a summary of its classification, and nothing else
— not the writers' prompts, not what they retrieved, not their reasoning. That isolation is
the point: an auditor shown the working tends to check the working rather than the result, and
the result is what a reader of the sheet relies on.

It reports and never edits, and its findings never send an agent back to try again. An
auditor that could trigger retries would be able to drive the document towards whatever it
prefers, with no deterministic check standing behind it; the supervisor weighs the findings
instead (#13).
"""

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.models import (
    MixtureClassification,
    SafetyDataSheet,
    VerificationIssue,
)
from sds_agent.verification.checks import duplicate_prose, undetermined_fields

AUDITOR_PROMPT_VERSION = "v1"
AUDITOR_NAME = "auditor"
TEMPLATE_MODEL = "template"

MAX_UNDETERMINED_BEFORE_WARNING = 3
"""How many blank fields a section may have before the auditor says so.

A sheet from a system with no measured data will leave many fields undetermined, and saying so
once per section is useful. Saying so once per field is noise a reviewer learns to skip.
"""


class AuditFinding(BaseModel):
    """One thing the auditor noticed."""

    model_config = ConfigDict(extra="forbid")

    section: int | None = Field(default=None, description="The SDS section number, 1 to 16.")
    field: str | None = Field(default=None, description="The field name, where it is one.")
    issue: str = Field(description="What is wrong, in one or two sentences.")
    severity: Literal["error", "warning", "info"] = "warning"
    suggestion: str = Field(default="", description="One sentence on what would fix it.")


class AuditReport(BaseModel):
    """What the auditor concluded about the whole draft."""

    model_config = ConfigDict(extra="forbid")

    findings: list[AuditFinding] = Field(default_factory=list)
    summary: str = Field(default="", description="One or two sentences on the draft overall.")


def classification_summary(classification: MixtureClassification) -> str:
    """The classification as the auditor is shown it: the conclusions, not the derivations."""
    label = classification.label
    hazards = (
        "\n".join(
            f"- {hazard.hazard_class.value}, Category {hazard.category}, {hazard.h_code}"
            for hazard in classification.hazards
        )
        or "- not classified for any hazard"
    )
    statements = ", ".join(statement.code for statement in label.hazard_statements) or "none"
    precautionary = (
        ", ".join(statement.code for statement in label.precautionary_statements) or "none"
    )
    return (
        f"Rule pack: {classification.rule_pack}\n"
        f"Hazards:\n{hazards}\n"
        f"Signal word: {label.signal_word or 'none'}\n"
        f"Pictograms: {', '.join(label.pictograms) or 'none'}\n"
        f"Hazard statements: {statements}\n"
        f"Precautionary statements: {precautionary}\n"
        f"Data gaps recorded: {len(classification.data_gaps)}"
    )


def document_for_audit(sds: SafetyDataSheet) -> str:
    """The assembled sections, rendered for reading.

    Built from the document alone, so nothing about how it was written can leak in.
    """
    lines: list[str] = []
    for number in range(1, 17):
        section = sds.section(number)
        lines.append(f"## SECTION {number} ({type(section).__name__})")
        if number == 2:
            lines.extend(_hazard_section_lines(sds))
            continue
        for name, value in section.model_dump(mode="json").items():
            lines.append(f"- {name}: {_render(value)}")
    return "\n".join(lines)


def _hazard_section_lines(sds: SafetyDataSheet) -> list[str]:
    """Section 2, without the rule engine's derivations.

    The classification summary above already states every hazard and label element. Dumping
    the section whole would repeat all of it and add each hazard's derivation — the engine's
    own working, in full, as JSON — which buries the document the auditor is here to read.
    """
    section = sds.section_2
    other = [hazard.model_dump(mode="json") for hazard in section.other_hazards]
    return [
        "- classification: as given in the classification summary above",
        f"- label_notes: {_render(section.label_notes)}",
        f"- other_hazards: {_render(other)}",
        f"- data_gaps recorded: {len(section.classification.data_gaps)}",
    ]


def _render(value: Any) -> str:
    """One field as a line of the audit view."""
    if isinstance(value, dict):
        if "text" in value:
            citations = ", ".join(value.get("citations") or []) or "no citation"
            return f"{value['text']} [{citations}]"
        if "reason" in value:
            return f"NOT DETERMINED — {value['reason']}"
        return str(value)
    if isinstance(value, list):
        if not value:
            return "(empty)"
        return " | ".join(_render(item) for item in value)
    return str(value) if value not in (None, "") else "(empty)"


@dataclass
class Auditor:
    """Reviews a finished draft. ``client`` is None in template mode."""

    client: Any = None
    prompt_version: str = AUDITOR_PROMPT_VERSION
    name: str = AUDITOR_NAME
    last_report: AuditReport | None = field(default=None)
    exhausted: bool = False
    """True once every credentialled link was spent and the deterministic audit stood in."""

    def review(
        self, sds: SafetyDataSheet, classification: MixtureClassification
    ) -> list[VerificationIssue]:
        """Audit one draft and return its findings as L4 issues.

        The deterministic audit is the last link here too. L4 is advisory — its findings go
        to the supervisor and move no verdict — so a spent quota must not be the thing that
        ends a run; the checks this class can make without a model still get made, and the
        manifest records that is what happened.
        """
        from sds_agent.llm.client import AllProvidersExhausted

        if self.client is None:
            report = self._template_report(sds, classification)
        else:
            try:
                report = self._llm_report(sds, classification)
            except AllProvidersExhausted:
                self.exhausted = True
                report = self._template_report(sds, classification)
        self.last_report = report
        return [as_issue(finding) for finding in report.findings]

    @property
    def model_name(self) -> str:
        """What the manifest records for the audit."""
        if self.client is None or self.exhausted:
            return TEMPLATE_MODEL
        records = getattr(self.client, "records", None)
        if not records:
            return "none"
        latest = records[-1]
        return f"{latest.provider}/{latest.model}" + (" (cached)" if latest.cache_hit else "")

    # ----------------------------------------------------------------------------------
    # LLM mode
    # ----------------------------------------------------------------------------------

    def _llm_report(
        self, sds: SafetyDataSheet, classification: MixtureClassification
    ) -> AuditReport:
        """Ask a model to review the draft."""
        from sds_agent.agents.sections import load_prompt, run_async

        messages = [
            {"role": "system", "content": load_prompt("auditor", self.prompt_version)},
            {
                "role": "user",
                "content": (
                    "## CLASSIFICATION SUMMARY\n"
                    f"{classification_summary(classification)}\n\n"
                    "## THE DOCUMENT\n"
                    f"{document_for_audit(sds)}"
                ),
            },
        ]
        return run_async(
            self.client.structured(messages, AuditReport, prompt_version=self.prompt_version)
        )

    # ----------------------------------------------------------------------------------
    # Template mode
    # ----------------------------------------------------------------------------------

    def _template_report(
        self, sds: SafetyDataSheet, classification: MixtureClassification
    ) -> AuditReport:
        """Audit without a model: completeness, and prose that repeats itself.

        These are the two things worth saying that need no judgement — a count of what a
        section left blank, and the same sentence answering two different questions.
        """
        findings: list[AuditFinding] = []

        blanks = undetermined_fields(sds)
        for number in sorted(blanks):
            names = blanks[number]
            if len(names) < MAX_UNDETERMINED_BEFORE_WARNING:
                continue
            findings.append(
                AuditFinding(
                    section=number,
                    field=None,
                    issue=(
                        f"{len(names)} of this section's fields are not determined: "
                        f"{', '.join(names)}."
                    ),
                    severity="warning",
                    suggestion=(
                        "Supply measured data for the mixture, or confirm that a stated "
                        "absence is acceptable for this section before issue."
                    ),
                )
            )

        for text, places in sorted(duplicate_prose(sds).items()):
            findings.append(
                AuditFinding(
                    section=int(places[0].split(".")[0]),
                    field=places[0].split(".", 1)[1],
                    issue=(
                        f"the same text appears in {len(places)} fields ({', '.join(places)}): "
                        f"{text[:70]!r}."
                    ),
                    severity="info",
                    suggestion=(
                        "Each field answers a different question; write the one that answers "
                        "this field's, or state that it has no answer."
                    ),
                )
            )

        determined = sum(
            1
            for number in range(1, 17)
            for value in sds.section(number).model_dump().values()
            if isinstance(value, dict) and "text" in value
        )
        return AuditReport(
            findings=findings,
            summary=(
                f"Deterministic audit: {determined} field(s) carry cited prose, "
                f"{sum(len(v) for v in blanks.values())} are a stated absence, "
                f"{len(findings)} finding(s) raised. No model reviewed this draft."
            ),
        )


def as_issue(finding: AuditFinding) -> VerificationIssue:
    """One audit finding as an L4 verification issue.

    ``info`` becomes a warning: the issue model carries two severities, and an audit note is
    never a thing that blocks.
    """
    return VerificationIssue(
        layer="L4",
        section=finding.section,
        field=finding.field,
        rule_id=f"L4.auditor.{_slug(finding.issue)}",
        message=finding.issue
        + (f" Suggestion: {finding.suggestion}" if finding.suggestion else ""),
        severity="error" if finding.severity == "error" else "warning",
    )


def _slug(text: str) -> str:
    """A short stable-ish key for an audit finding, so findings can be counted by kind."""
    words = [word for word in "".join(c if c.isalnum() else " " for c in text).split()][:4]
    return "_".join(word.casefold() for word in words) or "finding"


def audit_manifest_entry(auditor: Auditor) -> dict[str, str]:
    """What the run manifest records about the audit."""
    return {AUDITOR_NAME: auditor.model_name}
