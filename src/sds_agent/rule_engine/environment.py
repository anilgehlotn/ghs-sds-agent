"""Hazardous to the aquatic environment — UN GHS Ch. 4.1.

Both rules are summations against a 25% threshold, so the margin is the additive one:
``(sum(weight x C / 25%) - 1) x 100``.
"""

from sds_agent.models import DataGap, HazardClass, MixtureHazard
from sds_agent.rule_engine import rules
from sds_agent.rule_engine.contributions import (
    ComponentData,
    MixtureContext,
    Outcome,
    Term,
    additive_derivation,
    normalise_category,
    ratio_sum,
)


def _is_relevant(component: ComponentData, category: str) -> bool:
    """Cat 1 ingredients count from 0.1%, everything else from 1%."""
    cutoff = (
        rules.AQUATIC_CAT1_RELEVANT_CUTOFF_PCT
        if normalise_category(category) in rules.AQUATIC_M_APPLIES_TO
        else rules.AQUATIC_RELEVANT_CUTOFF_PCT
    )
    return component.concentration_pct >= cutoff


def _m_factor(
    component: ComponentData, hazard_class: HazardClass, category: str
) -> tuple[float, str, DataGap | None]:
    """The M-factor for a Cat 1 ingredient, defaulting to 1 and reporting the gap."""
    if normalise_category(category) not in rules.AQUATIC_M_APPLIES_TO:
        return 1.0, "no M-factor applies to this category", None
    found = component.m_factor(hazard_class)
    if found is not None:
        return float(found.value), f"M-factor {found.value}", None
    gap = DataGap(
        field="m_factors",
        component=component.name,
        impact=(
            "a Cat 1 aquatic ingredient has no M-factor, so M=1 was used and the summation "
            "may be understated"
        ),
        recommendation="supply the substance's M-factor with its source",
    )
    return (
        float(rules.AQUATIC_DEFAULT_M_FACTOR),
        f"no M-factor on the substance; M={rules.AQUATIC_DEFAULT_M_FACTOR} assumed",
        gap,
    )


def classify_aquatic_acute(context: MixtureContext) -> Outcome:
    """Classify acute aquatic toxicity Cat 1 by summation (Ch. 4.1)."""
    terms: list[Term] = []
    gaps: list[DataGap] = []
    for component in context.components:
        found = component.classification_in(HazardClass.AQUATIC_ACUTE, {"1"})
        if found is None or not _is_relevant(component, found.category):
            continue
        weight, note, gap = _m_factor(component, HazardClass.AQUATIC_ACUTE, found.category)
        if gap is not None:
            gaps.append(gap)
        terms.append(
            Term(
                component=component.name,
                category=normalise_category(found.category),
                concentration_pct=component.concentration_pct,
                limit_pct=rules.AQUATIC_SUMMATION_LIMIT_PCT,
                weight=weight,
                value=weight,
                notes=(note,),
            )
        )

    total = ratio_sum(terms)
    if total < 1.0:
        return Outcome(data_gaps=gaps)
    return Outcome(
        hazards=[
            MixtureHazard(
                hazard_class=HazardClass.AQUATIC_ACUTE,
                category="1",
                h_code=rules.AQUATIC_ACUTE_H_CODE,
                derivation=additive_derivation(rules.AQUATIC_ACUTE_RULE, terms, total),
                confidence="high",
            )
        ],
        data_gaps=gaps,
    )


def classify_aquatic_chronic(context: MixtureContext) -> Outcome:
    """Classify chronic aquatic toxicity, most severe category first (Ch. 4.1)."""
    gaps: list[DataGap] = []
    seen_gap_components: set[str] = set()

    for target in ("1", "2", "3", "4"):
        weights = rules.AQUATIC_CHRONIC_WEIGHTS[target]
        terms: list[Term] = []
        for component in context.components:
            found = component.classification_in(HazardClass.AQUATIC_CHRONIC, weights.keys())
            if found is None or not _is_relevant(component, found.category):
                continue
            category = normalise_category(found.category)
            base_weight = weights[category]
            m_factor, note, gap = _m_factor(component, HazardClass.AQUATIC_CHRONIC, found.category)
            if gap is not None and component.name not in seen_gap_components:
                gaps.append(gap)
                seen_gap_components.add(component.name)
            notes = [note]
            if base_weight != 1.0:
                notes.append(f"Cat {category} weighted x{base_weight:g} for target Cat {target}")
            terms.append(
                Term(
                    component=component.name,
                    category=category,
                    concentration_pct=component.concentration_pct,
                    limit_pct=rules.AQUATIC_SUMMATION_LIMIT_PCT,
                    weight=base_weight * m_factor,
                    value=m_factor,
                    notes=tuple(notes),
                )
            )

        total = ratio_sum(terms)
        if total >= 1.0:
            return Outcome(
                hazards=[
                    MixtureHazard(
                        hazard_class=HazardClass.AQUATIC_CHRONIC,
                        category=target,
                        h_code=rules.AQUATIC_CHRONIC_H_CODES[target],
                        derivation=additive_derivation(rules.AQUATIC_CHRONIC_RULE, terms, total),
                        confidence="high",
                    )
                ],
                data_gaps=gaps,
            )
    return Outcome(data_gaps=gaps)
