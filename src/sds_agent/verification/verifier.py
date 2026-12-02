"""``verify_sds``: run every layer over one safety data sheet and report what is wrong.

Deliberately a free function over a finished document rather than a step inside the graph.
#18 will take sheets this system produced, inject faults into them, and count how many of
those faults the layers catch — which only means something if the verifier can be pointed at
a document it did not watch being built.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sds_agent.models import (
    MixtureClassification,
    MixtureInput,
    SafetyDataSheet,
    VerificationIssue,
)
from sds_agent.verification.checks import (
    check_cross_section,
    check_grounding,
    check_rule_consistency,
    check_structure,
)
from sds_agent.verification.fields import owner_of
from sds_agent.verification.rules import CROSS_SECTION_RULES, CrossSectionRule

LAYER_ORDER = ("L0", "L1", "L2", "L3", "L4", "L5")
"""Issues are reported in layer order: structure before meaning before grounding."""


@dataclass
class VerificationSettings:
    """What to check, and with what.

    ``retriever`` is injected rather than loaded: the index is built locally and git-ignored,
    so a caller that has one passes it and a caller that does not still gets L0 to L2 in full.
    """

    retriever: Any = None
    claim_support: bool = False
    """The LLM claim-support judge. Off by default: it costs money and can be wrong."""

    claim_judge: Any = None
    table: Sequence[CrossSectionRule] = CROSS_SECTION_RULES


def verify_sds(
    sds: SafetyDataSheet,
    classification: MixtureClassification,
    mixture_input: MixtureInput,
    *,
    settings: VerificationSettings | None = None,
) -> list[VerificationIssue]:
    """Every problem the deterministic layers can find in one sheet.

    Reports only. The sheet is not touched, and the order of the returned list is layer then
    section, so the first issue is the most structural.
    """
    active = settings or VerificationSettings()
    issues: list[VerificationIssue] = []
    issues.extend(check_structure(sds, classification, mixture_input))
    issues.extend(check_rule_consistency(sds, classification))
    issues.extend(check_cross_section(sds, classification, active.table))
    issues.extend(check_grounding(sds, retriever=active.retriever))

    if active.claim_support and active.claim_judge is not None:
        issues.extend(active.claim_judge.check(sds))

    return sorted(issues, key=_order)


def _order(issue: VerificationIssue) -> tuple[int, int, str]:
    """Layer, then section, then rule id."""
    layer = LAYER_ORDER.index(issue.layer) if issue.layer in LAYER_ORDER else len(LAYER_ORDER)
    return layer, issue.section or 0, issue.rule_id


def errors(issues: Sequence[VerificationIssue]) -> list[VerificationIssue]:
    """The issues that block a pass and trigger a retry."""
    return [one for one in issues if one.severity == "error"]


def warnings(issues: Sequence[VerificationIssue]) -> list[VerificationIssue]:
    """The issues a reviewer should see but which do not block."""
    return [one for one in issues if one.severity == "warning"]


def issues_by_agent(issues: Sequence[VerificationIssue]) -> dict[str, list[VerificationIssue]]:
    """Group errors by the agent that owns the section they are in.

    An issue with no section, or in a section no agent owns, belongs to nobody and is left
    out: there is no one to send it to, and the supervisor reports it instead.
    """
    grouped: dict[str, list[VerificationIssue]] = {}
    for one in issues:
        if one.section is None:
            continue
        owner = owner_of(one.section)
        if owner is None:
            continue
        grouped.setdefault(owner, []).append(one)
    return grouped


def summarise(issues: Sequence[VerificationIssue]) -> dict[str, Any]:
    """Counts worth printing after a run."""
    by_layer: dict[str, int] = {}
    by_rule: dict[str, int] = {}
    for one in issues:
        by_layer[one.layer] = by_layer.get(one.layer, 0) + 1
        by_rule[one.rule_id] = by_rule.get(one.rule_id, 0) + 1
    return {
        "total": len(issues),
        "errors": len(errors(issues)),
        "warnings": len(warnings(issues)),
        "by_layer": dict(sorted(by_layer.items())),
        "by_rule": dict(sorted(by_rule.items(), key=lambda item: (-item[1], item[0]))),
    }
