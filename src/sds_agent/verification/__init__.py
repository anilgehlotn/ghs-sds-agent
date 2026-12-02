"""The verification layers: structure, rule consistency, cross-section, grounding.

L0 to L3 are deterministic and run on every draft. L4 is the auditor, in
``sds_agent.agents.auditor``. L5 is the supervisor's final compliance check, in
``sds_agent.verification.compliance``: deterministic, with an optional model review that can
add notes and nothing else.
"""

from sds_agent.verification.checks import (
    NON_PROVISION_CITATIONS,
    check_cross_section,
    check_grounding,
    check_rule_consistency,
    check_structure,
    duplicate_prose,
    page_span,
    undetermined_fields,
)
from sds_agent.verification.compliance import (
    CHECK_IDS,
    DETERMINISTIC_LAYERS,
    NOT_DETERMINED_PREFIX,
    NUMERIC_FIELDS,
    NUMERIC_SECTIONS,
    RESTATED_CHECKS,
    TEMPLATE_REVIEW_NOTE,
    ComplianceCheck,
    ComplianceReviewer,
    ComplianceStatus,
    FinalComplianceReport,
    components_without_concentration,
    components_without_hazard_data,
    configured_reviewer,
    final_compliance,
    sections_of,
    unidentified_components,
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
    "CHECK_IDS",
    "CROSS_SECTION_RULES",
    "DETERMINISTIC_LAYERS",
    "NON_PROVISION_CITATIONS",
    "NOT_DETERMINED_PREFIX",
    "NUMERIC_FIELDS",
    "NUMERIC_SECTIONS",
    "RESTATED_CHECKS",
    "RULES_BY_ID",
    "SECTION_OWNERS",
    "TEMPLATE_REVIEW_NOTE",
    "ClaimJudge",
    "ComplianceCheck",
    "ComplianceReviewer",
    "ComplianceStatus",
    "CrossSectionRule",
    "FinalComplianceReport",
    "SupportVerdict",
    "VerificationSettings",
    "check_cross_section",
    "check_grounding",
    "check_rule_consistency",
    "check_structure",
    "components_without_concentration",
    "components_without_hazard_data",
    "configured_reviewer",
    "duplicate_prose",
    "errors",
    "final_compliance",
    "is_determined",
    "issues_by_agent",
    "owner_of",
    "page_span",
    "rules_table",
    "sections_of",
    "summarise",
    "unidentified_components",
    "undetermined_fields",
    "verify_sds",
    "warnings",
]
