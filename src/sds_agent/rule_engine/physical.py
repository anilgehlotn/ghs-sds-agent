"""Physical hazard classes: flammable liquids, and the classes that need mixture testing."""

from sds_agent.models import Confidence, DataGap, Derivation, HazardClass, MixtureHazard
from sds_agent.rule_engine import rules
from sds_agent.rule_engine.contributions import (
    MixtureContext,
    Outcome,
    Term,
    most_severe,
    normalise_category,
    severity_key,
    single_ingredient_derivation,
)

TEST_ONLY_CLASSES: tuple[HazardClass, ...] = (
    HazardClass.OXIDISING_LIQUID,
    HazardClass.CORROSIVE_TO_METALS,
)


def _measured_category(flash_point_c: float, boiling_point_c: float | None) -> tuple[str, bool]:
    """The flammable liquid category from measured data, and whether a boiling point was assumed.

    A flash point below 23 C with no initial boiling point could be Cat 1 or Cat 2. The more
    severe option is taken, at low confidence, rather than under-classifying the mixture.

    Returns an empty category when the flash point is above the Cat 3 limit.
    """
    if flash_point_c < rules.FLAMMABLE_CAT1_FLASH_POINT_MAX_C:
        if boiling_point_c is None:
            return "1", True
        if boiling_point_c <= rules.FLAMMABLE_CAT1_BOILING_POINT_MAX_C:
            return "1", False
        return "2", False
    if flash_point_c <= rules.FLAMMABLE_CAT3_FLASH_POINT_MAX_C:
        return "3", False
    return "", False


def classify_flammable_liquid(context: MixtureContext) -> Outcome:
    """Classify flammable liquids from measured data, else estimate from components (Ch. 2.6)."""
    test_data = context.test_data
    if test_data is not None and test_data.flash_point_c is not None:
        category, boiling_point_assumed = _measured_category(
            test_data.flash_point_c, test_data.initial_boiling_point_c
        )
        if not category:
            return Outcome()

        boiling_point = test_data.initial_boiling_point_c
        boiling_text = "not measured" if boiling_point is None else f"{boiling_point:g} C"
        computation = (
            f"flash point {test_data.flash_point_c:g} C, initial boiling point {boiling_text} "
            f"-> Cat {category}"
        )
        gaps: list[DataGap] = []
        confidence: Confidence = "high"
        if boiling_point_assumed:
            confidence = "low"
            computation = f"{computation}; {rules.FLAMMABLE_BOILING_POINT_ASSUMPTION}"
            gaps.append(
                DataGap(
                    field="initial_boiling_point_c",
                    component=None,
                    impact=(
                        "Cat 1 and Cat 2 cannot be told apart without the initial boiling point, "
                        "so the more severe Cat 1 was assigned"
                    ),
                    recommendation="measure the initial boiling point of the mixture",
                )
            )
        return Outcome(
            hazards=[
                MixtureHazard(
                    hazard_class=HazardClass.FLAMMABLE_LIQUID,
                    category=category,
                    h_code=rules.FLAMMABLE_H_CODES[category],
                    derivation=Derivation(
                        rule_id=rules.FLAMMABLE_MEASURED_RULE.rule_id,
                        inputs=[],
                        computation=computation,
                        citation=rules.FLAMMABLE_MEASURED_RULE.citation,
                        # A flash point against a band boundary, not a concentration against
                        # a limit: there is no threshold the margin could be a percentage of.
                        margin_pct=None,
                        margin_unit="not_applicable",
                    ),
                    confidence=confidence,
                )
            ],
            data_gaps=gaps,
        )

    candidates: list[tuple[str, Term]] = []
    for component in context.above(rules.FLAMMABLE_RELEVANT_CUTOFF_PCT):
        classifications = component.classifications(HazardClass.FLAMMABLE_LIQUID)
        category = most_severe(c.category for c in classifications)
        if category is None:
            continue
        category = normalise_category(category)
        if category not in rules.FLAMMABLE_H_CODES:
            continue
        candidates.append(
            (
                category,
                Term(
                    component=component.name,
                    category=category,
                    concentration_pct=component.concentration_pct,
                    limit_pct=rules.FLAMMABLE_RELEVANT_CUTOFF_PCT,
                    notes=(rules.FLAMMABLE_ESTIMATE_ASSUMPTION,),
                ),
            )
        )

    if not candidates:
        return Outcome()

    category, term = min(candidates, key=lambda pair: severity_key(pair[0]))
    derivation = single_ingredient_derivation(rules.FLAMMABLE_ESTIMATE_RULE, term)
    derivation = derivation.model_copy(
        update={
            "computation": (
                f"most severe flammable component present at or above "
                f"{rules.FLAMMABLE_RELEVANT_CUTOFF_PCT:g}%: {term.component} at "
                f"{term.concentration_pct:g}% is Cat {category} -> mixture estimated Cat {category}"
            ),
            # The category comes from the most severe flammable component's own category, so
            # the ingredient margin ``single_ingredient_derivation`` computed means nothing
            # here and is dropped along with its unit.
            "margin_pct": None,
            "margin_unit": "not_applicable",
        }
    )
    return Outcome(
        hazards=[
            MixtureHazard(
                hazard_class=HazardClass.FLAMMABLE_LIQUID,
                category=category,
                h_code=rules.FLAMMABLE_H_CODES[category],
                derivation=derivation,
                confidence="low",
            )
        ],
        data_gaps=[
            DataGap(
                field="flash_point_c",
                component=None,
                impact=(
                    "the flammable liquid category is estimated from the components, not "
                    "measured on the mixture, so it may be wrong in either direction"
                ),
                recommendation=(
                    "measure the flash point of the mixture, and the initial boiling point if "
                    "the flash point is below 23 C"
                ),
            )
        ],
    )


def flag_test_only_classes(context: MixtureContext) -> Outcome:
    """Report the classes this engine will not classify without testing the mixture."""
    gaps: list[DataGap] = []
    for hazard_class in TEST_ONLY_CLASSES:
        carriers = [
            component.name
            for component in context.components
            if component.classifications(hazard_class)
        ]
        if not carriers:
            continue
        gaps.append(
            DataGap(
                field=hazard_class.value,
                component=", ".join(carriers),
                impact=(
                    f"{hazard_class.value} is not classified for the mixture: it requires "
                    "testing of the mixture, which no component data can substitute for"
                ),
                recommendation=(
                    f"test the mixture for {hazard_class.value} ({rules.TEST_ONLY_RULE.citation})"
                ),
            )
        )
    return Outcome(data_gaps=gaps)
