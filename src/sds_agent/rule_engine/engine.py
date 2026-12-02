"""The deterministic GHS mixture classification engine.

No LLM, no network. Given the mixture's components and the substance data resolved for them,
this returns the hazard classes the mixture takes, each with the derivation that produced it.

Only the most severe category of each hazard class is returned, with one documented exception:
STOT single exposure Cat 3 is reported per effect (H335, H336) alongside any Cat 1 or Cat 2
result, because those are different effects rather than a weaker form of the same one.

Label elements — pictograms, signal word, P statements — are not built here.
"""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.models import (
    Component,
    DataGap,
    DerivationInput,
    HazardClass,
    MixtureHazard,
    SubstanceRecord,
)
from sds_agent.rule_engine import environment, health, physical
from sds_agent.rule_engine.contributions import (
    Outcome,
    build_context,
    normalise_category,
)
from sds_agent.rule_engine.inputs import MixtureTestData
from sds_agent.rule_engine.rules import RULE_PACK, SKIN_CAT1_CATEGORIES


class ClassificationResult(BaseModel):
    """What the engine concluded about one mixture."""

    model_config = ConfigDict(extra="forbid")

    rule_pack: str = RULE_PACK
    hazards: list[MixtureHazard] = Field(default_factory=list)
    data_gaps: list[DataGap] = Field(default_factory=list)


def classify_hazards(
    components: Sequence[Component],
    substances: dict[str, SubstanceRecord],
    test_data: MixtureTestData | None = None,
) -> ClassificationResult:
    """Classify a mixture under the ``un-ghs-rev11-clp-aligned`` rule pack.

    ``substances`` is keyed by the component's IUPAC name, matched case-insensitively. A
    component with no concentration is excluded from every rule; a component with no record, or
    an unresolved one, is treated as being of unknown hazard. Both are reported as data gaps.
    """
    context, gaps = build_context(components, substances, test_data)
    hazards: list[MixtureHazard] = []
    data_gaps: list[DataGap] = list(gaps)

    def collect(outcome: Outcome) -> None:
        hazards.extend(outcome.hazards)
        data_gaps.extend(outcome.data_gaps)

    collect(health.classify_acute_toxicity(context))

    skin = health.classify_skin_corrosion_irritation(context)
    collect(skin)
    skin_cat1 = [
        hazard
        for hazard in skin.hazards
        if normalise_category(hazard.category) in SKIN_CAT1_CATEGORIES
    ]

    eye_outcome, covered_note = health.classify_serious_eye_damage_irritation(
        context, mixture_is_skin_cat1=bool(skin_cat1)
    )
    collect(eye_outcome)
    if skin_cat1:
        # Skin Corr. Cat 1 carries Eye Dam. Cat 1 with it, so the implied hazard is
        # classified rather than merely mentioned. The eye additivity path returns nothing for
        # Cat 1 in this case, so there is exactly one H318 either way.
        hazards.append(health.implied_eye_damage(skin_cat1[0]))
        if covered_note is not None:
            _record_eye_coverage(hazards, skin_cat1[0], covered_note)

    collect(health.classify_respiratory_sensitisation(context))
    collect(health.classify_skin_sensitisation(context))
    collect(health.classify_germ_cell_mutagenicity(context))
    collect(health.classify_carcinogenicity(context))
    collect(health.classify_reproductive_toxicity(context))
    collect(health.flag_lactation_effects(context))
    collect(health.classify_stot_single_exposure(context))
    collect(health.classify_stot_repeated_exposure(context))
    collect(health.classify_aspiration_hazard(context))
    collect(environment.classify_aquatic_acute(context))
    collect(environment.classify_aquatic_chronic(context))
    collect(physical.classify_flammable_liquid(context))
    collect(physical.flag_test_only_classes(context))

    return ClassificationResult(rule_pack=RULE_PACK, hazards=hazards, data_gaps=data_gaps)


def _record_eye_coverage(
    hazards: list[MixtureHazard], skin_hazard: MixtureHazard, note: str
) -> None:
    """Note on the skin derivation that it carried eye Cat 1 with it.

    The eye hazard is classified in its own right; this records on the skin result that the
    additivity route for eye Cat 1 stood down in favour of the implication, so a reader of the
    skin derivation is not left wondering where H318 came from.
    """
    index = hazards.index(skin_hazard)
    derivation = skin_hazard.derivation
    updated = derivation.model_copy(
        update={
            "inputs": [
                *derivation.inputs,
                DerivationInput(
                    component="(mixture)",
                    category="1",
                    concentration_pct=None,
                    value=None,
                    note=note,
                ),
            ]
        }
    )
    hazards[index] = skin_hazard.model_copy(update={"derivation": updated})


def hazards_by_class(result: ClassificationResult) -> dict[HazardClass, list[MixtureHazard]]:
    """Group a result's hazards by hazard class, preserving order within each class."""
    grouped: dict[HazardClass, list[MixtureHazard]] = {}
    for hazard in result.hazards:
        grouped.setdefault(hazard.hazard_class, []).append(hazard)
    return grouped
