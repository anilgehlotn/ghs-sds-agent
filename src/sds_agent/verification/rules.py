"""The cross-section table: what a classified hazard obliges the rest of the sheet to say.

This is L2, and it is a table on purpose. Each row is one reviewable claim of the form "a
mixture classified X must address Y in section Z, because R" — which is the kind of statement a
safety professional can check without reading any code, and the kind that needs adding to as
more hazard classes are covered.

**Which severity, and why it matters.** An ``error`` sends the owning agent back to try again,
so it must be a thing the agent can actually fix from what it has. A field that can be written
from the precautionary statements the rule engine already selected — first aid, protective
equipment, storage, disposal — is fixable, so its absence is an error. A field that could only
be filled by a measurement nobody has taken is not fixable by rewriting, so its absence is a
warning: the reviewer sees the gap, and the graph does not spend two retries failing to invent
a number.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sds_agent.models import HazardClass

Requirement = Literal["determined", "cites_or_mentions", "undetermined"]
"""What a rule asks of a field.

``determined`` — it must say something. ``cites_or_mentions`` — it must cite one of the given
codes or mention one of the given words. ``undetermined`` — it must *not* say anything, which
is how a scope boundary is enforced.
"""

FLAMMABLE_H_CODES = frozenset({"H224", "H225", "H226"})
"""Flammable liquids. H222/H223 aerosols are not yet classified by the engine."""

CORROSIVE_SKIN_H_CODES = frozenset({"H314"})
"""Skin corrosion. Implies serious eye damage, so it triggers the eye rules too."""

SERIOUS_EYE_DAMAGE_H_CODES = frozenset({"H314", "H318"})
"""Serious eye damage, whether from skin corrosion or on its own."""

INHALATION_H_CODES = frozenset({"H330", "H331", "H332", "H335", "H336"})
"""Hazards arising by breathing the mixture in."""

AQUATIC_H_CODES = frozenset({"H400", "H410", "H411", "H412", "H413"})
"""Hazardous to the aquatic environment, short-term or long-term."""

CMR_H_CODE_PREFIXES = ("H340", "H341", "H350", "H351", "H360", "H361")
"""Mutagenicity, carcinogenicity and reproductive toxicity.

Matched by prefix because the reproductive codes carry an effect letter — H360F, H360D,
H360FD, H361f, H361d, H361fd — and every one of them is a CMR classification.
"""

ACUTE_TOXICITY_CLASSES = frozenset(
    {
        HazardClass.ACUTE_TOXICITY_ORAL,
        HazardClass.ACUTE_TOXICITY_DERMAL,
        HazardClass.ACUTE_TOXICITY_INHALATION,
    }
)
"""Classes whose numerical measures Section 11 must report."""

IGNITION_WORDS = ("heat", "ignition", "spark", "flame", "no smoking", "static")
"""Words that show Section 7 has addressed keeping a flammable away from ignition."""


@dataclass(frozen=True)
class CrossSectionRule:
    """One obligation a classified hazard places on another section."""

    rule_id: str
    section: int
    field: str
    requirement: Requirement
    reason: str
    severity: Literal["error", "warning"] = "error"
    h_codes: frozenset[str] = frozenset()
    h_code_prefixes: tuple[str, ...] = ()
    hazard_classes: frozenset[HazardClass] = frozenset()
    cites_any: tuple[str, ...] = ()
    mentions_any: tuple[str, ...] = ()
    always: bool = False
    """True for a rule that applies whatever the mixture is classified as."""

    def triggered_by(
        self, h_codes: Sequence[str], hazard_classes: Sequence[HazardClass]
    ) -> list[str]:
        """What in this classification activates the rule, for the issue message."""
        if self.always:
            return ["always"]
        found = sorted(set(h_codes) & self.h_codes)
        found += sorted(
            code
            for code in set(h_codes)
            if self.h_code_prefixes and code.startswith(self.h_code_prefixes)
        )
        found += sorted(
            hazard_class.value for hazard_class in set(hazard_classes) & self.hazard_classes
        )
        return sorted(set(found))


CROSS_SECTION_RULES: tuple[CrossSectionRule, ...] = (
    # ---------------------------------------------------------------------------- flammable
    CrossSectionRule(
        rule_id="L2.flammable.fire_fighting_media",
        section=5,
        field="suitable_media",
        requirement="determined",
        h_codes=FLAMMABLE_H_CODES,
        reason="A flammable mixture must say what to put a fire out with.",
    ),
    CrossSectionRule(
        rule_id="L2.flammable.handling_keeps_from_ignition",
        section=7,
        field="safe_handling",
        requirement="cites_or_mentions",
        h_codes=FLAMMABLE_H_CODES,
        cites_any=("P210",),
        mentions_any=IGNITION_WORDS,
        reason=(
            "Keeping a flammable away from heat and ignition sources is the central handling "
            "precaution; P210 is the statement that says so."
        ),
    ),
    CrossSectionRule(
        rule_id="L2.flammable.conditions_to_avoid",
        section=10,
        field="conditions_to_avoid",
        requirement="determined",
        severity="warning",
        h_codes=FLAMMABLE_H_CODES,
        reason=(
            "Section 10 should name the conditions that make a flammable dangerous, though "
            "the specific conditions are substance data rather than something the label gives."
        ),
    ),
    # -------------------------------------------------------------- corrosion and eye damage
    CrossSectionRule(
        rule_id="L2.corrosive.first_aid_skin",
        section=4,
        field="skin_contact",
        requirement="determined",
        h_codes=CORROSIVE_SKIN_H_CODES,
        reason="A mixture that destroys skin must say what to do when it touches skin.",
    ),
    CrossSectionRule(
        rule_id="L2.corrosive.skin_protection",
        section=8,
        field="skin_protection",
        requirement="determined",
        h_codes=CORROSIVE_SKIN_H_CODES,
        reason="Skin corrosion requires protective equipment for the skin.",
    ),
    CrossSectionRule(
        rule_id="L2.eye_damage.first_aid_eye",
        section=4,
        field="eye_contact",
        requirement="determined",
        h_codes=SERIOUS_EYE_DAMAGE_H_CODES,
        reason=(
            "Serious eye damage is irreversible and immediate rinsing is what limits it, so "
            "Section 4 must give the eye procedure."
        ),
    ),
    CrossSectionRule(
        rule_id="L2.eye_damage.eye_protection",
        section=8,
        field="eye_protection",
        requirement="determined",
        h_codes=SERIOUS_EYE_DAMAGE_H_CODES,
        reason="Serious eye damage requires eye protection to be specified.",
    ),
    # --------------------------------------------------------------------------- inhalation
    CrossSectionRule(
        rule_id="L2.inhalation.first_aid_inhalation",
        section=4,
        field="inhalation",
        requirement="determined",
        h_codes=INHALATION_H_CODES,
        reason="A hazard arising by inhalation must say what to do after breathing it in.",
    ),
    CrossSectionRule(
        rule_id="L2.inhalation.respiratory_protection",
        section=8,
        field="respiratory_protection",
        requirement="determined",
        severity="warning",
        h_codes=INHALATION_H_CODES,
        reason=(
            "Respiratory protection should be specified, though which respirator depends on "
            "exposure data this system does not hold."
        ),
    ),
    # ------------------------------------------------------------------------------- aquatic
    CrossSectionRule(
        rule_id="L2.aquatic.ecotoxicity",
        section=12,
        field="ecotoxicity",
        requirement="determined",
        h_codes=AQUATIC_H_CODES,
        reason=(
            "A mixture classified as hazardous to the aquatic environment must address its "
            "ecotoxicity; the aquatic hazard statements themselves state it."
        ),
    ),
    CrossSectionRule(
        rule_id="L2.aquatic.environmental_precautions",
        section=6,
        field="environmental_precautions",
        requirement="determined",
        h_codes=AQUATIC_H_CODES,
        reason="A release of an aquatic hazard must say how to keep it out of the environment.",
    ),
    CrossSectionRule(
        rule_id="L2.aquatic.disposal",
        section=13,
        field="disposal_methods",
        requirement="determined",
        h_codes=AQUATIC_H_CODES,
        reason="An aquatic hazard must not be disposed of without instruction.",
    ),
    # ----------------------------------------------------------------------------------- CMR
    CrossSectionRule(
        rule_id="L2.cmr.toxicological_summary",
        section=11,
        field="summaries",
        requirement="determined",
        h_code_prefixes=CMR_H_CODE_PREFIXES,
        reason=(
            "A carcinogenic, mutagenic or reproductively toxic classification is the most "
            "consequential thing an SDS carries; Section 11 must describe it, not only label it."
        ),
    ),
    CrossSectionRule(
        rule_id="L2.cmr.skin_protection",
        section=8,
        field="skin_protection",
        requirement="determined",
        h_code_prefixes=CMR_H_CODE_PREFIXES,
        reason="A CMR hazard requires skin protection, whatever the route of the effect.",
    ),
    # -------------------------------------------------------------------------- acute toxicity
    CrossSectionRule(
        rule_id="L2.acute_toxicity.estimates_reported",
        section=11,
        field="acute_toxicity_estimates",
        requirement="determined",
        hazard_classes=ACUTE_TOXICITY_CLASSES,
        reason=(
            "Annex 4 Section 11 asks for numerical measures of toxicity; where the engine "
            "derived an acute toxicity estimate, the sheet must report it."
        ),
    ),
    # ------------------------------------------------------------------------ scope boundary
    CrossSectionRule(
        rule_id="L2.transport.out_of_scope",
        section=14,
        field="un_number",
        requirement="undetermined",
        always=True,
        reason=(
            "Transport classification under the UN Model Regulations is outside this system's "
            "scope. A UN number appearing here would be invented, and a shipper would act on it."
        ),
    ),
    CrossSectionRule(
        rule_id="L2.transport.shipping_name_out_of_scope",
        section=14,
        field="proper_shipping_name",
        requirement="undetermined",
        always=True,
        reason="As above: the proper shipping name is assigned by transport classification.",
    ),
    CrossSectionRule(
        rule_id="L2.transport.hazard_class_out_of_scope",
        section=14,
        field="transport_hazard_class",
        requirement="undetermined",
        always=True,
        reason="As above: the transport hazard class is not the GHS hazard class.",
    ),
    CrossSectionRule(
        rule_id="L2.transport.packing_group_out_of_scope",
        section=14,
        field="packing_group",
        requirement="undetermined",
        always=True,
        reason="As above: the packing group follows from transport classification.",
    ),
)
"""Every cross-section obligation, grouped by the hazard that raises it."""


RULES_BY_ID: dict[str, CrossSectionRule] = {rule.rule_id: rule for rule in CROSS_SECTION_RULES}


def rules_table() -> list[dict[str, str]]:
    """The table as rows, for documentation and for printing in a report."""
    rows: list[dict[str, str]] = []
    for rule in CROSS_SECTION_RULES:
        if rule.always:
            trigger = "always"
        else:
            trigger = ", ".join(
                [
                    *sorted(rule.h_codes),
                    *(f"{prefix}*" for prefix in rule.h_code_prefixes),
                    *sorted(hazard.value for hazard in rule.hazard_classes),
                ]
            )
        rows.append(
            {
                "rule_id": rule.rule_id,
                "trigger": trigger,
                "requires": f"{rule.section}.{rule.field} {rule.requirement}",
                "severity": rule.severity,
            }
        )
    return rows


__all__ = [
    "ACUTE_TOXICITY_CLASSES",
    "AQUATIC_H_CODES",
    "CMR_H_CODE_PREFIXES",
    "CORROSIVE_SKIN_H_CODES",
    "CROSS_SECTION_RULES",
    "FLAMMABLE_H_CODES",
    "IGNITION_WORDS",
    "INHALATION_H_CODES",
    "RULES_BY_ID",
    "SERIOUS_EYE_DAMAGE_H_CODES",
    "CrossSectionRule",
    "Requirement",
    "rules_table",
]
