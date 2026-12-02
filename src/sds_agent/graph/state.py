"""The state the graph carries from the input to the finished document.

One mutable fact about the shape matters: three agents write their sections in the same
superstep, so ``sections`` needs a reducer or LangGraph refuses the concurrent update. Every
other field has a single writer, so the default last-write-wins is what is wanted — in
particular ``issues``, which ``verify`` recomputes in full on each pass rather than appending
to, so a problem fixed on a retry stops being reported.
"""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.models import (
    ComplianceReport,
    MixtureClassification,
    MixtureInput,
    RunManifest,
    SafetyDataSheet,
    SectionStatus,
    SubstanceRecord,
    VerificationIssue,
)
from sds_agent.verification.compliance import FinalComplianceReport


def merge_sections(left: dict[int, Any] | None, right: dict[int, Any] | None) -> dict[int, Any]:
    """Combine section maps written in the same superstep, the later write winning."""
    return {**(left or {}), **(right or {})}


class SDSState(BaseModel):
    """Everything known about one run, at any point in the graph."""

    model_config = ConfigDict(extra="forbid")

    input: MixtureInput
    substances: dict[str, SubstanceRecord] = Field(default_factory=dict)
    """Resolved records, keyed by the component's IUPAC name, casefolded."""

    classification: MixtureClassification | None = None
    label_notes: list[str] = Field(default_factory=list)

    sections: Annotated[dict[int, Any], merge_sections] = Field(default_factory=dict)
    """Section number to section model. Written by three agents at once, hence the reducer."""

    section_status: dict[int, SectionStatus] = Field(default_factory=dict)
    input_issues: list[VerificationIssue] = Field(default_factory=list)
    """L0 problems with the input itself, kept apart so a later pass cannot drop them."""

    issues: list[VerificationIssue] = Field(default_factory=list)
    retry_counts: dict[str, int] = Field(default_factory=dict)
    """How many times each agent has been retried. Never more than ``MAX_RETRIES``."""

    feedback: dict[str, list[VerificationIssue]] = Field(default_factory=dict)
    """The issues each agent is being asked to fix on its current retry."""

    pending_retries: list[str] = Field(default_factory=list)
    """Agents the router should send the run back to, decided by ``verify``."""

    audit_findings: list[VerificationIssue] = Field(default_factory=list)
    """The auditor's L4 findings.

    Kept apart from ``issues`` on purpose: ``verify`` routes errors back to the agent that
    owns the section, and an auditor finding must never do that. An LLM auditor able to force
    retries could steer the document towards whatever it prefers with no deterministic check
    behind it; the supervisor weighs these instead.
    """

    compliance: ComplianceReport | None = None
    final_compliance: FinalComplianceReport | None = None
    """L5's own report: the deterministic checks, the verdict and every reason behind it.

    ``compliance`` is the document's field and carries only pass/fail, the issues and a
    summary, because the shared models are not this issue's to change. The full L5 report is
    what the renderers write to Appendix C and to the JSON, so it is kept beside it rather
    than squeezed into it.
    """

    manifest: RunManifest | None = None
    sds: SafetyDataSheet | None = None

    grounding: str = ""
    """What grounded this run's prose, as ``Grounding.describe`` words it.

    A string rather than the object: this is state a renderer reads, and the renderers must
    report what the run had without being able to retrieve anything themselves. Empty only
    before ``assemble`` has run.
    """

    @property
    def error_issues(self) -> list[VerificationIssue]:
        """Every issue that must block a pass, from validation and verification alike."""
        return [issue for issue in (*self.input_issues, *self.issues) if issue.severity == "error"]
