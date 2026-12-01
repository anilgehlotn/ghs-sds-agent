"""Checking what the LLM wrote before it reaches a document.

Two checks, matching two verification layers:

* **L3, citation grounding.** A citation must be one of the passages the agent supplied, or an
  Annex 3 code for a precautionary statement that is actually on this mixture's label. Anything
  else is dropped and reported: an invented citation is worse than none, because it looks
  checkable and is not.
* **L1, rule consistency.** An H-code written into prose must be one the rule engine assigned.
  This is the boundary the whole design rests on — the model may describe a hazard, never
  classify one — and prose is the one place it could be crossed without touching a field.

Both return :class:`VerificationIssue`, which the graph already knows how to route back to the
agent that caused it.
"""

import re
from dataclasses import dataclass

from sds_agent.agents.grounding import GroundingChunk
from sds_agent.agents.outputs import ProseField
from sds_agent.agents.statements import (
    H_CODE_RE,
    P_CODE_RE,
    allowed_statement_citations,
    statement_citation,
)
from sds_agent.models import (
    CitedText,
    MixtureClassification,
    VerificationIssue,
    not_determined,
)
from sds_agent.models.sds import SectionValue

H_CODE_IN_TEXT_RE = re.compile(r"\bH\d{3}\b")
"""An H-code mentioned in prose."""

CITATION_RULE_ID = "L3.citation.not_in_context"
UNCITED_RULE_ID = "L3.citation.claim_not_cited"
H_CODE_RULE_ID = "L1.hazard.h_code_not_classified"

NO_DATA_PHRASES = (
    "no data available",
    "not available",
    "no information available",
    "none known",
)
"""Ways of saying a field has nothing behind it.

Such a field is a stated absence, not a claim, so it needs no citation — and it is recorded as
a ``NotDetermined`` rather than as prose, which is what keeps "every CitedText is cited" an
invariant instead of a convention.
"""

NO_DATA_REASON = (
    "No data available — no GHS statement or cited provision covers this field for this "
    "classification"
)


def says_no_data(text: str) -> bool:
    """True when the text is an admission of absence rather than a claim."""
    stripped = text.strip().casefold().rstrip(".")
    return any(phrase in stripped for phrase in NO_DATA_PHRASES)


@dataclass
class CitationPolicy:
    """What one agent's prose is allowed to cite, and how to resolve an id to a citation."""

    by_id: dict[str, str]
    """Context passage id to its formatted citation."""

    statement_citations: set[str]
    """Annex 3 citations for the hazard and precautionary statements on this label."""

    @classmethod
    def build(
        cls, chunks: list[GroundingChunk], classification: MixtureClassification
    ) -> "CitationPolicy":
        """The policy for one agent's run."""
        return cls(
            by_id={chunk.chunk_id: chunk.citation for chunk in chunks},
            statement_citations=allowed_statement_citations(classification),
        )

    @property
    def allowed_citations(self) -> set[str]:
        """Every citation string the prose may carry."""
        return set(self.by_id.values()) | self.statement_citations

    def resolve(self, reference: str) -> str | None:
        """The citation a reference means, or None when it is not allowed.

        A reference may be a context passage id, a citation string copied verbatim, or a
        precautionary code — models reach for all three, and all three are checkable.
        """
        candidate = reference.strip()
        if not candidate:
            return None
        if candidate in self.by_id:
            return self.by_id[candidate]
        if candidate in self.allowed_citations:
            return candidate
        bare = candidate.replace(" ", "")
        if P_CODE_RE.match(bare) or H_CODE_RE.match(bare):
            citation = statement_citation(bare)
            return citation if citation in self.statement_citations else None
        return None


def validate_prose(
    field_name: str,
    section: int,
    prose: ProseField,
    policy: CitationPolicy,
    classification: MixtureClassification,
    *,
    source_type: str = "llm",
) -> tuple[SectionValue, list[VerificationIssue]]:
    """Turn one prose field into a section value, reporting what could not be verified.

    A field survives as prose only if every claim in it is cited to something the agent was
    actually given. Otherwise it becomes a stated absence: an unverifiable citation is dropped
    and reported, and text left with nothing behind it is not published at all. The issue
    forces the section to be reviewed, and meanwhile the document makes no claim it cannot
    support.
    """
    issues: list[VerificationIssue] = []
    citations: list[str] = []
    for reference in prose.citation_ids:
        resolved = policy.resolve(reference)
        if resolved is None:
            issues.append(
                VerificationIssue(
                    layer="L3",
                    section=section,
                    field=field_name,
                    rule_id=CITATION_RULE_ID,
                    message=(
                        f"cited {reference!r}, which was not in the context supplied to the "
                        "agent; cite only the passage ids given, or a precautionary or hazard "
                        "statement code on this mixture's label"
                    ),
                    severity="error",
                )
            )
            continue
        if resolved not in citations:
            citations.append(resolved)

    classified = {hazard.h_code for hazard in classification.hazards}
    for code in sorted(set(H_CODE_IN_TEXT_RE.findall(prose.text))):
        if code not in classified:
            issues.append(
                VerificationIssue(
                    layer="L1",
                    section=section,
                    field=field_name,
                    rule_id=H_CODE_RULE_ID,
                    message=(
                        f"text mentions {code}, which the rule engine did not assign to this "
                        f"mixture (assigned: {', '.join(sorted(classified)) or 'none'})"
                    ),
                    severity="error",
                )
            )

    if citations:
        return CitedText(
            text=prose.text,
            citations=citations,
            source_type=source_type,  # type: ignore[arg-type]
        ), issues

    if says_no_data(prose.text) or not prose.text.strip():
        return not_determined(NO_DATA_REASON), issues

    issues.append(
        VerificationIssue(
            layer="L3",
            section=section,
            field=field_name,
            rule_id=UNCITED_RULE_ID,
            message=(
                "text makes a claim with no citation that could be verified; every claim must "
                "cite a supplied passage id or a statement code, or the field must say that no "
                "data is available"
            ),
            severity="error",
        )
    )
    return not_determined(NO_DATA_REASON), issues


def feedback_block(issues: list[VerificationIssue]) -> str:
    """The issues as the prompt presents them on a retry."""
    if not issues:
        return ""
    lines = [
        f"- [{issue.layer} {issue.rule_id}] section {issue.section}, "
        f"field {issue.field}: {issue.message}"
        for issue in issues
    ]
    return (
        "## FIX THESE ISSUES\n"
        "Your previous answer was rejected for the following reasons. Correct each one; "
        "leave everything else as it was.\n" + "\n".join(lines)
    )
