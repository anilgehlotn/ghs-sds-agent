"""Every numeric threshold, conversion value, H-code and citation used by the rule engine.

Nothing in this package may hard-code a threshold anywhere else. Each rule carries the citation
a human can check it against, and ``verified`` stays ``False`` until someone has compared it with
the official text.

Rule pack: UN GHS Rev. 11 building blocks with EU CLP-aligned cut-off choices — no Acute Tox.
Cat 5, no Skin Irrit. Cat 3, no Eye Irrit. Cat 2B, no Aquatic Acute 2/3, no Flam. Liq. Cat 4.

Interpretations
---------------
Decisions this engine makes that the official text does not settle outright. Each one is
visible in the derivations it affects, and each needs checking against the Purple Book.

- Eye limit fallback: an ingredient with no eye SCL but a skin Cat 1 SCL is governed by that
  skin SCL for its eye contribution, not by the generic eye limit.
- Hard 1% relevance cut-off: ingredients below 1% are excluded, with no "reason to suspect"
  override. Aquatic Cat 1 ingredients are the documented exception, at 0.1%.
- Converted ATEs are rated high confidence, because the conversion table is prescribed; only
  the gas-versus-vapour form guess lowers confidence to medium.
- Inhalation forms are evaluated separately and the most severe result kept, because ppmV and
  mg/L values cannot be summed.
- STOT SE Cat 3 is reported alongside any Cat 1 or Cat 2 result, because respiratory
  irritation and narcosis are different effects rather than a weaker form of the same one.
- A measured flash point below 23 C with no initial boiling point is classified Cat 1, the
  more severe of the two possibilities, at low confidence.
- An ingredient classified plain Cat 1 with no sub-category letter is not counted toward 1A or
  1B; a mixture that needs such ingredients to reach the threshold is reported as Cat 1 with
  no letter.
- SCL bands for classes absent from the substance classification are treated as classifications
  for mixture purposes.
- Skin Corr. Cat 1 is read as implying Eye Dam. Cat 1 for a *mixture*, although §3.3.2.5 states
  the implication for substances. The alternative is to leave a corrosive mixture unclassified
  for an effect it certainly has, and the mixture additivity route in Table 3.3.3 agrees
  wherever it applies. The implied hazard is a classification; it is the *label* that omits
  H318 beside H314, under the redundancy rule.
"""

from dataclasses import dataclass
from typing import Final

from sds_agent.models import HazardClass

RULE_PACK: Final = "un-ghs-rev11-clp-aligned"
"""Identifier recorded on every classification result."""


@dataclass(frozen=True)
class Rule:
    """One classification rule: its id, where it comes from, and whether a human checked it."""

    rule_id: str
    citation: str
    verified: bool = False


# --------------------------------------------------------------------------------------
# Category families. Categories are compared case-insensitively after stripping.
# --------------------------------------------------------------------------------------

SKIN_CAT1_CATEGORIES: Final = frozenset({"1", "1A", "1B", "1C"})
SKIN_CAT2_CATEGORIES: Final = frozenset({"2"})
EYE_CAT1_CATEGORIES: Final = frozenset({"1", "1A", "1B"})
EYE_CAT2_CATEGORIES: Final = frozenset({"2", "2A"})
SENS_CAT1_CATEGORIES: Final = frozenset({"1", "1A", "1B"})
SENS_CAT1A_CATEGORIES: Final = frozenset({"1A"})
CMR_CAT1_CATEGORIES: Final = frozenset({"1", "1A", "1B"})
CMR_CAT2_CATEGORIES: Final = frozenset({"2"})

# --------------------------------------------------------------------------------------
# Acute toxicity — UN GHS Ch. 3.1
# --------------------------------------------------------------------------------------

ACUTE_TOX_RULE: Final = Rule(
    rule_id="acute_tox.ate_mix",
    citation="UN GHS Rev.11 §3.1.3.6.1 (additivity formula for ATE of a mixture)",
)
ACUTE_TOX_UNKNOWN_RULE: Final = Rule(
    rule_id="acute_tox.ate_mix_unknown_adjusted",
    citation="UN GHS Rev.11 §3.1.3.6.2.3 (ingredients of unknown acute toxicity >= 10%)",
)

ACUTE_RELEVANT_CUTOFF_PCT: Final = 1.0
"""Ingredients below this concentration are not relevant to acute toxicity."""

ACUTE_UNKNOWN_TRIGGER_PCT: Final = 10.0
"""Total unknown-toxicity concentration at or above which the formula is adjusted."""

ATE_UNITS: Final[dict[str, str]] = {
    "oral": "mg/kg",
    "dermal": "mg/kg",
    "inhalation_gas": "ppmV",
    "inhalation_vapour": "mg/L",
    "inhalation_dust_mist": "mg/L",
}

CONVERTED_ATE: Final[dict[str, dict[str, float]]] = {
    "oral": {"1": 0.5, "2": 5.0, "3": 100.0, "4": 500.0},
    "dermal": {"1": 5.0, "2": 50.0, "3": 300.0, "4": 1100.0},
    "inhalation_gas": {"1": 10.0, "2": 100.0, "3": 700.0, "4": 4500.0},
    "inhalation_vapour": {"1": 0.05, "2": 0.5, "3": 3.0, "4": 11.0},
    "inhalation_dust_mist": {"1": 0.005, "2": 0.05, "3": 0.5, "4": 1.5},
}
"""Point estimates used when an ingredient has a category but no measured ATE (§3.1.3.6.1)."""

ATE_MIX_CUTOFFS: Final[dict[str, tuple[tuple[str, float], ...]]] = {
    "oral": (("1", 5.0), ("2", 50.0), ("3", 300.0), ("4", 2000.0)),
    "dermal": (("1", 50.0), ("2", 200.0), ("3", 1000.0), ("4", 2000.0)),
    "inhalation_gas": (("1", 100.0), ("2", 500.0), ("3", 2500.0), ("4", 20000.0)),
    "inhalation_vapour": (("1", 0.5), ("2", 2.0), ("3", 10.0), ("4", 20.0)),
    "inhalation_dust_mist": (("1", 0.05), ("2", 0.5), ("3", 1.0), ("4", 5.0)),
}
"""ATE_mix upper bounds per category, most severe first."""

ACUTE_H_CODES: Final[dict[str, dict[str, str]]] = {
    "oral": {"1": "H300", "2": "H300", "3": "H301", "4": "H302"},
    "dermal": {"1": "H310", "2": "H310", "3": "H311", "4": "H312"},
    "inhalation": {"1": "H330", "2": "H330", "3": "H331", "4": "H332"},
}

INHALATION_FORMS: Final = ("inhalation_gas", "inhalation_vapour", "inhalation_dust_mist")

# --------------------------------------------------------------------------------------
# Skin corrosion / irritation — UN GHS Ch. 3.2
# --------------------------------------------------------------------------------------

SKIN_CAT1_RULE: Final = Rule(
    rule_id="skin_corr.cat1_additivity",
    citation="UN GHS Rev.11 §3.2.3.3.4, Table 3.2.3 (sum of Cat 1 ingredients >= 5%)",
)
SKIN_CAT2_RULE: Final = Rule(
    rule_id="skin_irrit.cat2_additivity",
    citation="UN GHS Rev.11 §3.2.3.3.4, Table 3.2.3 (10x Cat 1 + Cat 2 ingredients >= 10%)",
)

SKIN_RELEVANT_CUTOFF_PCT: Final = 1.0
SKIN_CAT1_LIMIT_PCT: Final = 5.0
"""Generic limit for Cat 1 ingredients summing to mixture Cat 1."""
SKIN_CAT1_IN_CAT2_LIMIT_PCT: Final = 1.0
"""Generic limit for Cat 1 ingredients summing to mixture Cat 2 (the 10x weighting)."""
SKIN_CAT2_LIMIT_PCT: Final = 10.0
"""Generic limit for Cat 2 ingredients summing to mixture Cat 2."""

SKIN_CAT1_SUBCATEGORY_ORDER: Final = ("1A", "1B", "1C")
"""Sub-category assignment order: 1A alone, then 1A+1B, then 1A+1B+1C."""

SKIN_PLAIN_CAT1_CATEGORY: Final = "1"
"""Category reported when only the unlettered Cat 1 ingredients carry the mixture over."""

SKIN_PLAIN_CAT1_NOTE: Final = (
    "the Cat 1 threshold is only reached once ingredients classified Cat 1 with no "
    "sub-category letter are included, so no sub-category is assigned"
)

SKIN_H_CODES: Final[dict[str, str]] = {"1": "H314", "2": "H315"}

# --------------------------------------------------------------------------------------
# Serious eye damage / eye irritation — UN GHS Ch. 3.3
# --------------------------------------------------------------------------------------

EYE_CAT1_RULE: Final = Rule(
    rule_id="eye_dam.cat1_additivity",
    citation="UN GHS Rev.11 §3.3.3.3.4, Table 3.3.3 (sum of Eye Cat 1 + Skin Cat 1 >= 3%)",
)
EYE_CAT2_RULE: Final = Rule(
    rule_id="eye_irrit.cat2_additivity",
    citation="UN GHS Rev.11 §3.3.3.3.4, Table 3.3.3 (10x Cat 1 + Cat 2 ingredients >= 10%)",
)

EYE_RELEVANT_CUTOFF_PCT: Final = 1.0
EYE_CAT1_LIMIT_PCT: Final = 3.0
EYE_CAT1_IN_CAT2_LIMIT_PCT: Final = 1.0
EYE_CAT2_LIMIT_PCT: Final = 10.0

EYE_H_CODES: Final[dict[str, str]] = {"1": "H318", "2": "H319"}

EYE_SKIN_SCL_NOTE: Final = (
    "the ingredient's skin SCL sets the concentration at which it acts as a Cat 1 ingredient, "
    "so that limit is used instead of the generic eye limit"
)

EYE_IMPLIED_BY_SKIN_RULE: Final = Rule(
    rule_id="eye_dam.cat1_implied_by_skin_cat1",
    citation=(
        "UN GHS Rev.11 \u00a73.3.2.5, p. 148 (substances classified as corrosive to skin, "
        "skin Category 1, are also deemed as inducing serious eye damage, eye Category 1; "
        "restated for non-test data at \u00a73.3.2.8.4, p. 149)"
    ),
)
"""Skin corrosion Cat 1 carries serious eye damage Cat 1 with it.

The provision is stated for substances. It is applied to a mixture classified skin Cat 1
because the effect it describes is a property of the material, not of how the material came to
be classified: something that destroys skin destroys the eye. The mixture additivity route in
Table 3.3.3 reaches the same place from the other direction, by counting skin Cat 1 ingredients
as eye Cat 1 ingredients, so the two agree wherever both apply.
"""

EYE_IMPLIED_BY_SKIN_NOTE: Final = "implied by Skin Corr. Cat 1"
"""The derivation note on the implied eye Cat 1 hazard."""

EYE_COVERED_BY_SKIN_NOTE: Final = (
    "serious eye damage Cat 1 is implied by skin corrosion Cat 1 and is classified as such; "
    "H318 is omitted from the label because H314 covers it"
)
"""Recorded on the skin derivation, so the skin result says what it carried with it.

The wording matters: H318 *is* in the classification. What omits it is the label, under the
statement redundancy rule, and conflating the two is the mix-up this note previously caused.
"""

# --------------------------------------------------------------------------------------
# Sensitisation — UN GHS Ch. 3.4 (non-additive)
# --------------------------------------------------------------------------------------

SKIN_SENS_RULE: Final = Rule(
    rule_id="skin_sens.cut_off",
    citation="UN GHS Rev.11 §3.4.4.1, Table 3.4.5 (Cat 1/1B >= 1.0%, Cat 1A >= 0.1%)",
)
RESP_SENS_RULE: Final = Rule(
    rule_id="resp_sens.cut_off",
    citation="UN GHS Rev.11 §3.4.4.1, Table 3.4.5 (Cat 1/1B >= 1.0%, Cat 1A >= 0.1%)",
)

SENS_CAT1_LIMIT_PCT: Final = 1.0
SENS_CAT1A_LIMIT_PCT: Final = 0.1

SKIN_SENS_H_CODE: Final = "H317"
RESP_SENS_H_CODE: Final = "H334"

# --------------------------------------------------------------------------------------
# CMR — UN GHS Ch. 3.5, 3.6, 3.7 (non-additive)
# --------------------------------------------------------------------------------------

MUTAGENICITY_RULE: Final = Rule(
    rule_id="muta.cut_off",
    citation="UN GHS Rev.11 §3.5.3.1, Table 3.5.2 (Cat 1A/1B >= 0.1%, Cat 2 >= 1.0%)",
)
CARCINOGENICITY_RULE: Final = Rule(
    rule_id="carc.cut_off",
    citation="UN GHS Rev.11 §3.6.3.1, Table 3.6.2 (Cat 1A/1B >= 0.1%, Cat 2 >= 1.0%)",
)
REPRODUCTIVE_RULE: Final = Rule(
    rule_id="repr.cut_off",
    citation="UN GHS Rev.11 §3.7.3.1, Table 3.7.2 (Cat 1A/1B >= 0.3%, Cat 2 >= 3.0%)",
)

MUTAGENICITY_LIMITS_PCT: Final[dict[str, float]] = {"1": 0.1, "2": 1.0}
CARCINOGENICITY_LIMITS_PCT: Final[dict[str, float]] = {"1": 0.1, "2": 1.0}
REPRODUCTIVE_LIMITS_PCT: Final[dict[str, float]] = {"1": 0.3, "2": 3.0}

MUTAGENICITY_H_CODES: Final[dict[str, str]] = {"1": "H340", "2": "H341"}
CARCINOGENICITY_H_CODES: Final[dict[str, str]] = {"1": "H350", "2": "H351"}
REPRODUCTIVE_H_CODES: Final[dict[str, str]] = {"1": "H360", "2": "H361"}
"""Fallbacks. The component's own code is carried through when it has suffix letters."""

LACTATION_H_CODE: Final = "H362"
"""Effects on or via lactation. This engine does not evaluate it."""

LACTATION_NOT_EVALUATED_NOTE: Final = "H362 not evaluated by the rule engine"

# --------------------------------------------------------------------------------------
# STOT — UN GHS Ch. 3.8, 3.9
# --------------------------------------------------------------------------------------

STOT_SE_RULE: Final = Rule(
    rule_id="stot_se.cut_off",
    citation="UN GHS Rev.11 §3.8.3.4.5, Table 3.8.1 (Cat 1 >= 10%; 1% <= Cat 1 < 10% -> Cat 2; "
    "Cat 2 >= 10% -> Cat 2)",
)
STOT_SE_CAT3_RULE: Final = Rule(
    rule_id="stot_se.cat3_additivity",
    citation="UN GHS Rev.11 §3.8.3.4.5 (Cat 3 ingredients summed per effect >= 20%)",
)
STOT_RE_RULE: Final = Rule(
    rule_id="stot_re.cut_off",
    citation="UN GHS Rev.11 §3.9.3.4.5, Table 3.9.1 (Cat 1 >= 10%; 1% <= Cat 1 < 10% -> Cat 2; "
    "Cat 2 >= 10% -> Cat 2)",
)

STOT_CAT1_TO_CAT1_LIMIT_PCT: Final = 10.0
STOT_CAT1_TO_CAT2_LIMIT_PCT: Final = 1.0
STOT_CAT2_TO_CAT2_LIMIT_PCT: Final = 10.0
STOT_CAT3_LIMIT_PCT: Final = 20.0

STOT_SE_H_CODES: Final[dict[str, str]] = {"1": "H370", "2": "H371"}
STOT_RE_H_CODES: Final[dict[str, str]] = {"1": "H372", "2": "H373"}
STOT_SE_CAT3_H_CODES: Final = ("H335", "H336")
"""Cat 3 is tracked per effect: respiratory irritation (H335) and narcosis (H336)."""

# --------------------------------------------------------------------------------------
# Aspiration hazard — UN GHS Ch. 3.10
# --------------------------------------------------------------------------------------

ASPIRATION_RULE: Final = Rule(
    rule_id="asp_tox.cat1_sum_and_viscosity",
    citation="UN GHS Rev.11 §3.10.3.3 (sum of Cat 1 ingredients >= 10% and kinematic "
    "viscosity <= 20.5 mm2/s at 40 C)",
)

ASPIRATION_SUM_LIMIT_PCT: Final = 10.0
ASPIRATION_VISCOSITY_LIMIT_MM2_S: Final = 20.5
ASPIRATION_H_CODE: Final = "H304"
ASPIRATION_VISCOSITY_ASSUMPTION: Final = (
    "kinematic viscosity of the mixture is unknown; assumed <= "
    f"{ASPIRATION_VISCOSITY_LIMIT_MM2_S} mm2/s at 40 C"
)

# --------------------------------------------------------------------------------------
# Hazardous to the aquatic environment — UN GHS Ch. 4.1
# --------------------------------------------------------------------------------------

AQUATIC_ACUTE_RULE: Final = Rule(
    rule_id="aquatic_acute.cat1_summation",
    citation="UN GHS Rev.11 §4.1.3.5.5, Table 4.1.1 (sum of M x Acute 1 ingredients >= 25%)",
)
AQUATIC_CHRONIC_RULE: Final = Rule(
    rule_id="aquatic_chronic.summation",
    citation="UN GHS Rev.11 §4.1.3.5.5, Table 4.1.2 (weighted sum of chronic ingredients >= 25%)",
)

AQUATIC_SUMMATION_LIMIT_PCT: Final = 25.0
AQUATIC_CAT1_RELEVANT_CUTOFF_PCT: Final = 0.1
AQUATIC_RELEVANT_CUTOFF_PCT: Final = 1.0
AQUATIC_DEFAULT_M_FACTOR: Final = 1

AQUATIC_CHRONIC_WEIGHTS: Final[dict[str, dict[str, float]]] = {
    "1": {"1": 1.0},
    "2": {"1": 10.0, "2": 1.0},
    "3": {"1": 100.0, "2": 10.0, "3": 1.0},
    "4": {"1": 1.0, "2": 1.0, "3": 1.0, "4": 1.0},
}
"""Weight applied to each ingredient category when testing a target chronic category.

The M-factor multiplies the Cat 1 weight; ``AQUATIC_CHRONIC_WEIGHTS["3"]["1"] = 100`` is the
``M x 100 x Chronic 1`` term of Table 4.1.2.
"""

AQUATIC_M_APPLIES_TO: Final = frozenset({"1"})
"""Only Cat 1 ingredient contributions are multiplied by the M-factor."""

AQUATIC_ACUTE_H_CODE: Final = "H400"
AQUATIC_CHRONIC_H_CODES: Final[dict[str, str]] = {
    "1": "H410",
    "2": "H411",
    "3": "H412",
    "4": "H413",
}

# --------------------------------------------------------------------------------------
# Flammable liquids — UN GHS Ch. 2.6
# --------------------------------------------------------------------------------------

FLAMMABLE_MEASURED_RULE: Final = Rule(
    rule_id="flam_liq.measured",
    citation="UN GHS Rev.11 §2.6.2, Table 2.6.1 (flash point and initial boiling point)",
)
FLAMMABLE_ESTIMATE_RULE: Final = Rule(
    rule_id="flam_liq.component_estimate",
    citation="UN GHS Rev.11 §2.6.4.2 (mixture flash point should be measured or calculated)",
)

FLAMMABLE_CAT1_FLASH_POINT_MAX_C: Final = 23.0
FLAMMABLE_CAT1_BOILING_POINT_MAX_C: Final = 35.0
FLAMMABLE_CAT3_FLASH_POINT_MAX_C: Final = 60.0
FLAMMABLE_RELEVANT_CUTOFF_PCT: Final = 1.0

FLAMMABLE_H_CODES: Final[dict[str, str]] = {"1": "H224", "2": "H225", "3": "H226"}
FLAMMABLE_ESTIMATE_ASSUMPTION: Final = (
    "no measured mixture flash point; category estimated from the most severe flammable "
    "component present at or above 1%"
)
FLAMMABLE_BOILING_POINT_ASSUMPTION: Final = (
    "initial boiling point of the mixture is unknown; Cat 1 assigned as the more severe of the "
    f"two possibilities either side of {FLAMMABLE_CAT1_BOILING_POINT_MAX_C} C"
)

# --------------------------------------------------------------------------------------
# Specific concentration limit bands as classifications
# --------------------------------------------------------------------------------------

SCL_BAND_CLASSIFICATION_RULE: Final = Rule(
    rule_id="scl.band_as_classification",
    citation="EU CLP Art. 10(1) and Annex VI Table 3, column 'Specific Conc. Limits, "
    "M-factors and ATE' (a specific concentration limit states the concentration at or above "
    "which a mixture containing the substance takes the stated classification)",
)
"""An Annex VI SCL band names a hazard class the substance itself may not be classified for.

Formaldehyde is the clearest case: its entry carries no STOT SE 3 classification, but its
limits column reads ``STOT SE 3; H335: C >= 5.0%``, which is a statement about mixtures. Such a
band is therefore treated as making the substance an ingredient of that class and category,
with the band's lower bound as its limit.
"""

SCL_BAND_NOTE: Final = "classified via Annex VI SCL band (substance not classified for this class)"
"""Recorded on every derivation input that relies on a band rather than a classification."""

SCL_BAND_H_CODES: Final[dict[HazardClass, dict[str, str]]] = {
    HazardClass.SKIN_CORROSION_IRRITATION: {
        "1": "H314",
        "1A": "H314",
        "1B": "H314",
        "1C": "H314",
        "2": "H315",
    },
    HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION: {
        "1": "H318",
        "1A": "H318",
        "1B": "H318",
        "2": "H319",
        "2A": "H319",
    },
    HazardClass.RESPIRATORY_SENSITISATION: {"1": "H334", "1A": "H334", "1B": "H334"},
    HazardClass.SKIN_SENSITISATION: {"1": "H317", "1A": "H317", "1B": "H317"},
    HazardClass.GERM_CELL_MUTAGENICITY: {
        "1": "H340",
        "1A": "H340",
        "1B": "H340",
        "2": "H341",
    },
    HazardClass.CARCINOGENICITY: {"1": "H350", "1A": "H350", "1B": "H350", "2": "H351"},
    HazardClass.REPRODUCTIVE_TOXICITY: {
        "1": "H360",
        "1A": "H360",
        "1B": "H360",
        "2": "H361",
    },
    HazardClass.STOT_SINGLE_EXPOSURE: {"1": "H370", "2": "H371", "3": "H335"},
    HazardClass.STOT_REPEATED_EXPOSURE: {"1": "H372", "2": "H373"},
    HazardClass.ASPIRATION_HAZARD: {"1": "H304"},
    HazardClass.AQUATIC_ACUTE: {"1": "H400"},
    HazardClass.AQUATIC_CHRONIC: {"1": "H410", "2": "H411", "3": "H412", "4": "H413"},
    HazardClass.FLAMMABLE_LIQUID: {"1": "H224", "2": "H225", "3": "H226"},
}
"""The H-code a band implies, by hazard class and category.

The model that carries a specific concentration limit records the hazard class and the
category but not the H-code, so it is reconstructed here. Every entry is one-to-one except
STOT SE Cat 3, which could in principle be H335 (respiratory irritation) or H336 (narcotic
effects); see :data:`STOT_SE_CAT3_BAND_EVIDENCE`.

Acute toxicity is deliberately absent: those classes are decided by the ATE formula, not by a
concentration band. The test-only classes are absent for the same reason as elsewhere.
"""

STOT_SE_CAT3_BAND_EVIDENCE: Final = (
    "Of the 660 rows with a limits column in Annex VI (ATP 23), 86 state a STOT SE Cat 3 band "
    "and every one of them names H335; none names H336. The Cat 3 band is therefore read as "
    "H335 (respiratory tract irritation)."
)
"""Why :data:`SCL_BAND_H_CODES` maps STOT SE Cat 3 to H335. Re-check when the ATP changes."""


def scl_band_h_code(hazard_class: HazardClass, category: str) -> str | None:
    """The H-code an SCL band implies, or None when this engine does not use that class."""
    return SCL_BAND_H_CODES.get(hazard_class, {}).get(category.strip().upper())


# --------------------------------------------------------------------------------------
# Label elements — pictogram precedence and statement redundancy
# --------------------------------------------------------------------------------------

GHS_CODES_FILENAME: Final = "ghs_codes.json"
"""The generated PubChem dataset, under ``rule_engine/data/``."""

PICTOGRAM_PRECEDENCE_RULE: Final = Rule(
    rule_id="label.pictogram_precedence",
    citation="UN GHS Rev.11 §1.4.10.5.3.1; EU CLP Art. 26 (pictogram precedence)",
)
STATEMENT_REDUNDANCY_RULE: Final = Rule(
    rule_id="label.statement_redundancy",
    citation="UN GHS Rev.11 Annex 3 §A3.1.2; EU CLP Art. 27 (redundant hazard statements)",
)

SKULL_PICTOGRAM: Final = "GHS06"
CORROSION_PICTOGRAM: Final = "GHS05"
HEALTH_HAZARD_PICTOGRAM: Final = "GHS08"
EXCLAMATION_PICTOGRAM: Final = "GHS07"

IRRITATION_H_CODES: Final = frozenset({"H315", "H319"})
"""Skin irritation and eye irritation: the GHS07 uses that GHS05 and GHS08 displace."""

SKIN_SENSITISATION_H_CODES: Final = frozenset({"H317"})
"""Skin sensitisation: the GHS07 use that a respiratory sensitiser's GHS08 displaces."""

RESPIRATORY_SENSITISATION_H_CODES: Final = frozenset({"H334"})
"""Respiratory sensitisation, which is what makes rule (c) apply."""

REDUNDANT_STATEMENTS: Final[dict[str, str]] = {"H318": "H314", "H400": "H410"}
"""A statement omitted when the statement it maps to is also on the label."""


# --------------------------------------------------------------------------------------
# Classes this engine will not classify without mixture test data
# --------------------------------------------------------------------------------------

TEST_ONLY_RULE: Final = Rule(
    rule_id="test_only.requires_mixture_testing",
    citation="UN GHS Rev.11 §2.13.4.1 and §2.16.4.1 (classification requires testing the mixture)",
)
