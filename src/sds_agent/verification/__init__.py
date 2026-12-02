"""The verification layers: structure, rule consistency, cross-section, grounding.

L0 to L3 are deterministic and run on every draft. L4 is the auditor, in
``sds_agent.agents.auditor``. L5, the supervisor's final compliance review, arrives in #13.
"""

from sds_agent.verification.checks import (
    NON_PROVISION_CITATIONS,
    check_cross_section,
    check_grounding,
    check_rule_consistency,
    check_structure,
    duplicate_prose,
    undetermined_fields,
)
from sds_agent.verification.fields import SECTION_OWNERS, is_determined, owner_of
from sds_agent.verification.judge import ClaimJudge, SupportVerdict
from sds_agent.verification.rules import (
    CROSS_SECTION_RULES,
    RULES_BY_ID,
    CrossSectionRule,
    rules_table,
)
from sds_agent.verification.verifier import (
    VerificationSettings,
    errors,
    issues_by_agent,
    summarise,
    verify_sds,
    warnings,
)

__all__ = [
    "CROSS_SECTION_RULES",
    "NON_PROVISION_CITATIONS",
    "RULES_BY_ID",
    "SECTION_OWNERS",
    "ClaimJudge",
    "CrossSectionRule",
    "SupportVerdict",
    "VerificationSettings",
    "check_cross_section",
    "check_grounding",
    "check_rule_consistency",
    "check_structure",
    "duplicate_prose",
    "errors",
    "is_determined",
    "issues_by_agent",
    "owner_of",
    "rules_table",
    "summarise",
    "undetermined_fields",
    "verify_sds",
    "warnings",
]
