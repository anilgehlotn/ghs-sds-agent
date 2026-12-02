"""Health hazard classes: acute toxicity, skin, eye, sensitisation, CMR, STOT, aspiration.

Margins follow one convention throughout. For an additive rule the margin is
``(sum(C / L) - 1) x 100`` — the percentage by which the additivity sum clears the threshold.
For a non-additive rule it is ``C - L`` in percentage points for the ingredient that decided the
result. Acute toxicity is additive in ``1 / ATE``, so its margin is
``(cut-off / ATE_mix - 1) x 100``.
"""

from collections.abc import Sequence

from sds_agent.models import (
    Confidence,
    DataGap,
    Derivation,
    DerivationInput,
    HazardClass,
    MixtureHazard,
)
from sds_agent.rule_engine import rules
from sds_agent.rule_engine.contributions import (
    ComponentData,
    MixtureContext,
    Outcome,
    Term,
    additive_derivation,
    carry_h_code,
    limit_for,
    most_severe,
    normalise_category,
    ratio_sum,
    resolve_limit,
    severity_key,
    single_ingredient_derivation,
)

ACUTE_ROUTE_CLASSES: dict[HazardClass, str] = {
    HazardClass.ACUTE_TOXICITY_ORAL: "oral",
    HazardClass.ACUTE_TOXICITY_DERMAL: "dermal",
    HazardClass.ACUTE_TOXICITY_INHALATION: "inhalation",
}


# --------------------------------------------------------------------------------------
# Acute toxicity — Ch. 3.1
# --------------------------------------------------------------------------------------


def _converted_ate(category: str, form: str) -> float | None:
    """The point estimate for a category, or None if the category is not a conversion key."""
    digits = "".join(ch for ch in normalise_category(category) if ch.isdigit())
    return rules.CONVERTED_ATE[form].get(digits)


def _acute_form_terms(
    component: ComponentData, hazard_class: HazardClass, group: str
) -> tuple[str, Term] | None:
    """Build one ingredient's acute toxicity term, and say which ATE form it belongs to."""
    if group == "inhalation":
        for form in rules.INHALATION_FORMS:
            estimate = component.ate(form)  # type: ignore[arg-type]
            if estimate is not None:
                return form, Term(
                    component=component.name,
                    category=None,
                    concentration_pct=component.concentration_pct,
                    limit_pct=estimate.value,
                    value=estimate.value,
                    notes=(f"measured ATE {estimate.value:g} {estimate.unit}",),
                )
        classification = component.classifications(hazard_class)
        if not classification:
            return None
        category = most_severe(c.category for c in classification) or ""
        is_gas = (component.physical_state or "").strip().casefold() == "gas"
        form = "inhalation_gas" if is_gas else "inhalation_vapour"
        converted = _converted_ate(category, form)
        if converted is None:
            return None
        form_note = (
            "physical state is gas, so the gas conversion table applies"
            if is_gas
            else "physical state is not gas, so the vapour conversion table is assumed"
        )
        return form, Term(
            component=component.name,
            category=category,
            concentration_pct=component.concentration_pct,
            limit_pct=converted,
            value=converted,
            notes=(
                f"converted ATE {converted:g} {rules.ATE_UNITS[form]} from Cat {category}",
                form_note,
            ),
        )

    estimate = component.ate(group)  # type: ignore[arg-type]
    if estimate is not None:
        return group, Term(
            component=component.name,
            category=None,
            concentration_pct=component.concentration_pct,
            limit_pct=estimate.value,
            value=estimate.value,
            notes=(f"measured ATE {estimate.value:g} {estimate.unit}",),
        )
    classification = component.classifications(hazard_class)
    if not classification:
        return None
    category = most_severe(c.category for c in classification) or ""
    converted = _converted_ate(category, group)
    if converted is None:
        return None
    return group, Term(
        component=component.name,
        category=category,
        concentration_pct=component.concentration_pct,
        limit_pct=converted,
        value=converted,
        notes=(f"converted ATE {converted:g} {rules.ATE_UNITS[group]} from Cat {category}",),
    )


def _ate_mix_hazard(
    hazard_class: HazardClass,
    group: str,
    form: str,
    terms: Sequence[Term],
    unknown_pct: float,
) -> MixtureHazard | None:
    """Apply the ATE_mix formula to one route form."""
    denominator = sum(term.concentration_pct / term.limit_pct for term in terms)
    if denominator <= 0:
        return None

    adjusted = unknown_pct >= rules.ACUTE_UNKNOWN_TRIGGER_PCT
    numerator = 100.0 - unknown_pct if adjusted else 100.0
    rule = rules.ACUTE_TOX_UNKNOWN_RULE if adjusted else rules.ACUTE_TOX_RULE
    if numerator <= 0:
        return None
    ate_mix = numerator / denominator

    category: str | None = None
    cutoff = 0.0
    for candidate, limit in rules.ATE_MIX_CUTOFFS[form]:
        if ate_mix <= limit:
            category, cutoff = candidate, limit
            break
    if category is None:
        return None

    unit = rules.ATE_UNITS[form]
    parts = " + ".join(f"{t.concentration_pct:g}/{t.limit_pct:g} [{t.component}]" for t in terms)
    computation = (
        f"{numerator:g}/ATE_mix = {parts} = {denominator:.6g} "
        f"=> ATE_mix = {ate_mix:.4g} {unit} <= {cutoff:g} {unit} (Cat {category})"
    )
    notes = [note for term in terms for note in term.notes]
    assumed = any("assumed" in note for note in notes)
    confidence: Confidence = "medium" if assumed else "high"

    return MixtureHazard(
        hazard_class=hazard_class,
        category=category,
        h_code=rules.ACUTE_H_CODES[group][category],
        derivation=Derivation(
            rule_id=rule.rule_id,
            inputs=[term.as_input() for term in terms],
            computation=computation,
            citation=rule.citation,
            margin_pct=(cutoff / ate_mix - 1.0) * 100.0,
            # A lower ATE is more hazardous, so the comparison runs the other way and the
            # denominator is the estimate rather than the cutoff: its own unit, not the
            # percentage of a threshold that a summation rule reports.
            margin_unit="percent_of_estimate",
        ),
        confidence=confidence,
    )


def classify_acute_toxicity(context: MixtureContext) -> Outcome:
    """Classify acute toxicity by route with the ATE_mix additivity formula (Ch. 3.1)."""
    hazards: list[MixtureHazard] = []
    gaps: list[DataGap] = []
    relevant = context.above(rules.ACUTE_RELEVANT_CUTOFF_PCT)
    unknown_pct = sum(c.concentration_pct for c in relevant if c.is_unknown)

    if unknown_pct >= rules.ACUTE_UNKNOWN_TRIGGER_PCT:
        gaps.append(
            DataGap(
                field="acute_toxicity_estimates",
                component=None,
                impact=(
                    f"{unknown_pct:g}% of the mixture is of unknown acute toxicity, so the "
                    "adjusted ATE_mix formula was used and the result may be understated"
                ),
                recommendation=(
                    "resolve the unknown components or supply their acute toxicity estimates"
                ),
            )
        )

    for hazard_class, group in ACUTE_ROUTE_CLASSES.items():
        by_form: dict[str, list[Term]] = {}
        for component in relevant:
            built = _acute_form_terms(component, hazard_class, group)
            if built is None:
                continue
            form, term = built
            by_form.setdefault(form, []).append(term)

        candidates = [
            hazard
            for form, terms in by_form.items()
            if (hazard := _ate_mix_hazard(hazard_class, group, form, terms, unknown_pct))
            is not None
        ]
        if candidates:
            hazards.append(min(candidates, key=lambda h: severity_key(h.category)))

    return Outcome(hazards=hazards, data_gaps=gaps)


# --------------------------------------------------------------------------------------
# Skin corrosion / irritation — Ch. 3.2
# --------------------------------------------------------------------------------------


def _skin_cat1_terms(context: MixtureContext) -> list[Term]:
    """Cat 1 ingredient contributions to mixture Cat 1."""
    terms = []
    for component in context.above(rules.SKIN_RELEVANT_CUTOFF_PCT):
        found = component.effective_in(
            HazardClass.SKIN_CORROSION_IRRITATION, rules.SKIN_CAT1_CATEGORIES
        )
        if found is None:
            continue
        limit, notes = resolve_limit(
            component,
            found,
            HazardClass.SKIN_CORROSION_IRRITATION,
            [found.category, "1"],
            rules.SKIN_CAT1_LIMIT_PCT,
        )
        terms.append(
            Term(
                component=component.name,
                category=found.category,
                concentration_pct=component.concentration_pct,
                limit_pct=limit,
                notes=notes,
            )
        )
    return terms


def _skin_cat1_subcategory(
    cat1_terms: Sequence[Term],
) -> tuple[str, list[DerivationInput]]:
    """Assign the Cat 1 sub-category, or plain Cat 1 when no letter can be justified.

    Only lettered ingredients count toward a sub-category: 1A alone, then 1A+1B, then
    1A+1B+1C. An ingredient classified Cat 1 with no letter cannot be placed in a
    sub-category, so a mixture that needs those ingredients to reach the threshold is reported
    as Cat 1 with no letter, and the derivation says so.
    """
    for candidate in rules.SKIN_CAT1_SUBCATEGORY_ORDER:
        allowed = {
            c
            for c in rules.SKIN_CAT1_SUBCATEGORY_ORDER
            if severity_key(c) <= severity_key(candidate)
        }
        subset = [term for term in cat1_terms if term.category in allowed]
        if ratio_sum(subset) >= 1.0:
            return candidate, []
    return rules.SKIN_PLAIN_CAT1_CATEGORY, [
        DerivationInput(
            component="(mixture)",
            category=rules.SKIN_PLAIN_CAT1_CATEGORY,
            concentration_pct=None,
            value=None,
            note=rules.SKIN_PLAIN_CAT1_NOTE,
        )
    ]


def classify_skin_corrosion_irritation(context: MixtureContext) -> Outcome:
    """Classify skin corrosion and irritation by additivity (Ch. 3.2)."""
    cat1_terms = _skin_cat1_terms(context)
    cat1_total = ratio_sum(cat1_terms)

    if cat1_total >= 1.0:
        subcategory, extra_inputs = _skin_cat1_subcategory(cat1_terms)
        return Outcome(
            hazards=[
                MixtureHazard(
                    hazard_class=HazardClass.SKIN_CORROSION_IRRITATION,
                    category=subcategory,
                    h_code=rules.SKIN_H_CODES["1"],
                    derivation=additive_derivation(
                        rules.SKIN_CAT1_RULE,
                        cat1_terms,
                        cat1_total,
                        extra_inputs=extra_inputs,
                    ),
                    confidence="high",
                )
            ]
        )

    cat2_terms: list[Term] = []
    for component in context.above(rules.SKIN_RELEVANT_CUTOFF_PCT):
        cat1 = component.effective_in(
            HazardClass.SKIN_CORROSION_IRRITATION, rules.SKIN_CAT1_CATEGORIES
        )
        cat2 = component.effective_in(
            HazardClass.SKIN_CORROSION_IRRITATION, rules.SKIN_CAT2_CATEGORIES
        )
        if cat1 is not None:
            limit, notes = resolve_limit(
                component,
                cat1,
                HazardClass.SKIN_CORROSION_IRRITATION,
                ["2"],
                rules.SKIN_CAT1_IN_CAT2_LIMIT_PCT,
            )
            cat2_terms.append(
                Term(
                    component=component.name,
                    category=cat1.category,
                    concentration_pct=component.concentration_pct,
                    limit_pct=limit,
                    notes=(*notes, "Cat 1 ingredient counted toward Cat 2 (10x weighting)"),
                )
            )
        elif cat2 is not None:
            limit, notes = resolve_limit(
                component,
                cat2,
                HazardClass.SKIN_CORROSION_IRRITATION,
                ["2"],
                rules.SKIN_CAT2_LIMIT_PCT,
            )
            cat2_terms.append(
                Term(
                    component=component.name,
                    category=cat2.category,
                    concentration_pct=component.concentration_pct,
                    limit_pct=limit,
                    notes=notes,
                )
            )

    cat2_total = ratio_sum(cat2_terms)
    if cat2_total >= 1.0:
        return Outcome(
            hazards=[
                MixtureHazard(
                    hazard_class=HazardClass.SKIN_CORROSION_IRRITATION,
                    category="2",
                    h_code=rules.SKIN_H_CODES["2"],
                    derivation=additive_derivation(rules.SKIN_CAT2_RULE, cat2_terms, cat2_total),
                    confidence="high",
                )
            ]
        )
    return Outcome()


# --------------------------------------------------------------------------------------
# Serious eye damage / eye irritation — Ch. 3.3
# --------------------------------------------------------------------------------------


def _eye_basis(component: ComponentData) -> tuple[str, str, bool] | None:
    """The category a component contributes with: its eye Cat 1, else its skin Cat 1.

    The third element says whether the contribution comes from the skin classification, which
    changes which specific concentration limit governs it.
    """
    eye = component.effective_in(
        HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, rules.EYE_CAT1_CATEGORIES
    )
    if eye is not None:
        origin = "eye Cat 1 from an Annex VI SCL band" if eye.from_scl else "eye Cat 1"
        return eye.category, origin, False
    skin = component.effective_in(HazardClass.SKIN_CORROSION_IRRITATION, rules.SKIN_CAT1_CATEGORIES)
    if skin is not None:
        return skin.category, "skin Cat 1 counted as eye Cat 1", True
    return None


def _eye_limit(
    component: ComponentData,
    *,
    eye_scl_categories: Sequence[str],
    generic_limit_pct: float,
) -> tuple[float, tuple[str, ...]]:
    """Resolve the eye limit for one ingredient.

    An eye SCL for the target category wins. Failing that, a substance that is also skin Cat 1
    is governed by its skin SCL for that Cat 1 band, because that limit is the concentration at
    which the substance acts as a Cat 1 ingredient at all. Only then does the generic eye limit
    apply.
    """
    scl = component.scl(HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, eye_scl_categories)
    if scl is not None:
        return scl.lower_pct, (f"limit {scl.lower_pct:g}% from the substance eye SCL",)

    skin_cat1 = component.classification_in(
        HazardClass.SKIN_CORROSION_IRRITATION, rules.SKIN_CAT1_CATEGORIES
    )
    if skin_cat1 is not None:
        skin_scl = component.scl(HazardClass.SKIN_CORROSION_IRRITATION, [skin_cat1.category, "1"])
        if skin_scl is not None:
            return skin_scl.lower_pct, (
                f"limit {skin_scl.lower_pct:g}% from the substance skin SCL",
                rules.EYE_SKIN_SCL_NOTE,
            )
    return generic_limit_pct, (f"limit {generic_limit_pct:g}% generic",)


def implied_eye_damage(skin_hazard: MixtureHazard) -> MixtureHazard:
    """Eye Cat 1, carried by a skin Cat 1 result.

    A separate hazard rather than a footnote on the skin one: a reader asking what this mixture
    is classified for must be told it causes serious eye damage, and a consumer of the
    classification — the label builder, Section 2 of the sheet, the verifier — should not have
    to infer one hazard from another. The label is where H318 is dropped beside H314.
    """
    return MixtureHazard(
        hazard_class=HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION,
        category="1",
        h_code=rules.EYE_H_CODES["1"],
        derivation=Derivation(
            rule_id=rules.EYE_IMPLIED_BY_SKIN_RULE.rule_id,
            inputs=[
                DerivationInput(
                    component="(mixture)",
                    category=skin_hazard.category,
                    concentration_pct=None,
                    value=None,
                    note=rules.EYE_IMPLIED_BY_SKIN_NOTE,
                )
            ],
            computation=(
                f"mixture is Skin Corr. {skin_hazard.category} ({skin_hazard.h_code}), "
                f"so it is also Eye Dam. 1 ({rules.EYE_H_CODES['1']})"
            ),
            citation=rules.EYE_IMPLIED_BY_SKIN_RULE.citation,
            # Carried from another hazard rather than computed against a threshold, so there
            # is no margin and nothing for one to be a percentage of.
            margin_unit="not_applicable",
        ),
        confidence=skin_hazard.confidence,
    )


def classify_serious_eye_damage_irritation(
    context: MixtureContext, *, mixture_is_skin_cat1: bool
) -> tuple[Outcome, str | None]:
    """Classify serious eye damage and eye irritation by additivity (Ch. 3.3).

    Returns the outcome and, when a Cat 1 result is suppressed because the mixture is already
    skin Cat 1, the note to record on the skin derivation.
    """
    cat1_terms: list[Term] = []
    for component in context.above(rules.EYE_RELEVANT_CUTOFF_PCT):
        basis = _eye_basis(component)
        if basis is None:
            continue
        category, origin, _ = basis
        limit, limit_notes = _eye_limit(
            component,
            eye_scl_categories=[category, "1"],
            generic_limit_pct=rules.EYE_CAT1_LIMIT_PCT,
        )
        cat1_terms.append(
            Term(
                component=component.name,
                category=category,
                concentration_pct=component.concentration_pct,
                limit_pct=limit,
                notes=(*limit_notes, origin),
            )
        )

    cat1_total = ratio_sum(cat1_terms)
    if cat1_total >= 1.0:
        if mixture_is_skin_cat1:
            return Outcome(), rules.EYE_COVERED_BY_SKIN_NOTE
        return (
            Outcome(
                hazards=[
                    MixtureHazard(
                        hazard_class=HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION,
                        category="1",
                        h_code=rules.EYE_H_CODES["1"],
                        derivation=additive_derivation(rules.EYE_CAT1_RULE, cat1_terms, cat1_total),
                        confidence="high",
                    )
                ]
            ),
            None,
        )

    cat2_terms: list[Term] = []
    for component in context.above(rules.EYE_RELEVANT_CUTOFF_PCT):
        basis = _eye_basis(component)
        if basis is not None:
            category, origin, _ = basis
            limit, limit_notes = _eye_limit(
                component,
                eye_scl_categories=["2"],
                generic_limit_pct=rules.EYE_CAT1_IN_CAT2_LIMIT_PCT,
            )
            cat2_terms.append(
                Term(
                    component=component.name,
                    category=category,
                    concentration_pct=component.concentration_pct,
                    limit_pct=limit,
                    notes=(
                        *limit_notes,
                        origin,
                        "Cat 1 ingredient counted toward Cat 2 (10x weighting)",
                    ),
                )
            )
            continue
        cat2 = component.effective_in(
            HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION, rules.EYE_CAT2_CATEGORIES
        )
        if cat2 is not None:
            limit, notes = resolve_limit(
                component,
                cat2,
                HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION,
                ["2"],
                rules.EYE_CAT2_LIMIT_PCT,
            )
            cat2_terms.append(
                Term(
                    component=component.name,
                    category=cat2.category,
                    concentration_pct=component.concentration_pct,
                    limit_pct=limit,
                    notes=notes,
                )
            )

    cat2_total = ratio_sum(cat2_terms)
    if cat2_total >= 1.0:
        return (
            Outcome(
                hazards=[
                    MixtureHazard(
                        hazard_class=HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION,
                        category="2",
                        h_code=rules.EYE_H_CODES["2"],
                        derivation=additive_derivation(rules.EYE_CAT2_RULE, cat2_terms, cat2_total),
                        confidence="high",
                    )
                ]
            ),
            None,
        )
    return Outcome(), None


# --------------------------------------------------------------------------------------
# Non-additive cut-off rules: sensitisation and CMR
# --------------------------------------------------------------------------------------


def _cut_off_outcome(
    context: MixtureContext,
    hazard_class: HazardClass,
    rule: rules.Rule,
    bands: Sequence[tuple[frozenset[str], float, str]],
) -> Outcome:
    """Classify a non-additive class: any single ingredient at or above its limit classifies.

    ``bands`` is ordered most severe first; each entry is the ingredient categories it covers,
    the generic limit, and the base H-code.
    """
    for categories, generic_limit, base_code in bands:
        best: tuple[Term, MixtureHazard] | None = None
        for component in context.components:
            found = component.effective_in(hazard_class, categories)
            if found is None:
                continue
            limit, notes = resolve_limit(
                component,
                found,
                hazard_class,
                [found.category, *sorted(categories)],
                generic_limit,
            )
            if component.concentration_pct < limit:
                continue
            term = Term(
                component=component.name,
                category=found.category,
                concentration_pct=component.concentration_pct,
                limit_pct=limit,
                notes=notes,
            )
            hazard = MixtureHazard(
                hazard_class=hazard_class,
                category=found.category,
                h_code=carry_h_code(found.h_code, base_code),
                derivation=single_ingredient_derivation(rule, term),
                confidence="high",
            )
            if best is None or term.ratio > best[0].ratio:
                best = (term, hazard)
        if best is not None:
            return Outcome(hazards=[best[1]])
    return Outcome()


def classify_skin_sensitisation(context: MixtureContext) -> Outcome:
    """Classify skin sensitisation (Ch. 3.4)."""
    return _cut_off_outcome(
        context,
        HazardClass.SKIN_SENSITISATION,
        rules.SKIN_SENS_RULE,
        [
            (rules.SENS_CAT1A_CATEGORIES, rules.SENS_CAT1A_LIMIT_PCT, rules.SKIN_SENS_H_CODE),
            (rules.SENS_CAT1_CATEGORIES, rules.SENS_CAT1_LIMIT_PCT, rules.SKIN_SENS_H_CODE),
        ],
    )


def classify_respiratory_sensitisation(context: MixtureContext) -> Outcome:
    """Classify respiratory sensitisation (Ch. 3.4)."""
    return _cut_off_outcome(
        context,
        HazardClass.RESPIRATORY_SENSITISATION,
        rules.RESP_SENS_RULE,
        [
            (rules.SENS_CAT1A_CATEGORIES, rules.SENS_CAT1A_LIMIT_PCT, rules.RESP_SENS_H_CODE),
            (rules.SENS_CAT1_CATEGORIES, rules.SENS_CAT1_LIMIT_PCT, rules.RESP_SENS_H_CODE),
        ],
    )


def classify_germ_cell_mutagenicity(context: MixtureContext) -> Outcome:
    """Classify germ cell mutagenicity (Ch. 3.5)."""
    return _cut_off_outcome(
        context,
        HazardClass.GERM_CELL_MUTAGENICITY,
        rules.MUTAGENICITY_RULE,
        [
            (
                rules.CMR_CAT1_CATEGORIES,
                rules.MUTAGENICITY_LIMITS_PCT["1"],
                rules.MUTAGENICITY_H_CODES["1"],
            ),
            (
                rules.CMR_CAT2_CATEGORIES,
                rules.MUTAGENICITY_LIMITS_PCT["2"],
                rules.MUTAGENICITY_H_CODES["2"],
            ),
        ],
    )


def classify_carcinogenicity(context: MixtureContext) -> Outcome:
    """Classify carcinogenicity (Ch. 3.6)."""
    return _cut_off_outcome(
        context,
        HazardClass.CARCINOGENICITY,
        rules.CARCINOGENICITY_RULE,
        [
            (
                rules.CMR_CAT1_CATEGORIES,
                rules.CARCINOGENICITY_LIMITS_PCT["1"],
                rules.CARCINOGENICITY_H_CODES["1"],
            ),
            (
                rules.CMR_CAT2_CATEGORIES,
                rules.CARCINOGENICITY_LIMITS_PCT["2"],
                rules.CARCINOGENICITY_H_CODES["2"],
            ),
        ],
    )


def classify_reproductive_toxicity(context: MixtureContext) -> Outcome:
    """Classify reproductive toxicity, carrying suffixed H-codes such as H360FD (Ch. 3.7)."""
    return _cut_off_outcome(
        context,
        HazardClass.REPRODUCTIVE_TOXICITY,
        rules.REPRODUCTIVE_RULE,
        [
            (
                rules.CMR_CAT1_CATEGORIES,
                rules.REPRODUCTIVE_LIMITS_PCT["1"],
                rules.REPRODUCTIVE_H_CODES["1"],
            ),
            (
                rules.CMR_CAT2_CATEGORIES,
                rules.REPRODUCTIVE_LIMITS_PCT["2"],
                rules.REPRODUCTIVE_H_CODES["2"],
            ),
        ],
    )


# --------------------------------------------------------------------------------------
# STOT — Ch. 3.8 and 3.9
# --------------------------------------------------------------------------------------


def _stot_bands(
    context: MixtureContext,
    hazard_class: HazardClass,
    rule: rules.Rule,
    h_codes: dict[str, str],
) -> MixtureHazard | None:
    """The most severe STOT result from the Cat 1 and Cat 2 ingredient cut-offs."""
    bands: list[tuple[str, frozenset[str], float]] = [
        ("1", frozenset({"1"}), rules.STOT_CAT1_TO_CAT1_LIMIT_PCT),
        ("2", frozenset({"1"}), rules.STOT_CAT1_TO_CAT2_LIMIT_PCT),
        ("2", frozenset({"2"}), rules.STOT_CAT2_TO_CAT2_LIMIT_PCT),
    ]
    for target, categories, generic_limit in bands:
        for component in context.components:
            found = component.effective_in(hazard_class, categories)
            if found is None:
                continue
            limit, notes = resolve_limit(
                component, found, hazard_class, [found.category], generic_limit
            )
            if component.concentration_pct < limit:
                continue
            term = Term(
                component=component.name,
                category=found.category,
                concentration_pct=component.concentration_pct,
                limit_pct=limit,
                notes=(
                    *notes,
                    f"Cat {found.category} ingredient gives mixture Cat {target}",
                ),
            )
            return MixtureHazard(
                hazard_class=hazard_class,
                category=target,
                h_code=carry_h_code(found.h_code, h_codes[target]),
                derivation=single_ingredient_derivation(rule, term),
                confidence="high",
            )
    return None


def classify_stot_single_exposure(context: MixtureContext) -> Outcome:
    """Classify STOT single exposure, with Cat 3 tracked per effect (Ch. 3.8).

    Cat 3 is not superseded by Cat 1 or Cat 2: respiratory irritation (H335) and narcotic
    effects (H336) are separate effects and are each reported when their sum reaches 20%.
    """
    hazards: list[MixtureHazard] = []
    severe = _stot_bands(
        context,
        HazardClass.STOT_SINGLE_EXPOSURE,
        rules.STOT_SE_RULE,
        rules.STOT_SE_H_CODES,
    )
    if severe is not None:
        hazards.append(severe)

    for effect_code in rules.STOT_SE_CAT3_H_CODES:
        terms: list[Term] = []
        for component in context.components:
            matched = False
            for found in component.classifications(HazardClass.STOT_SINGLE_EXPOSURE):
                if normalise_category(found.category) != "3":
                    continue
                if found.h_code.strip().upper() != effect_code:
                    continue
                matched = True
                limit, note = limit_for(
                    component,
                    HazardClass.STOT_SINGLE_EXPOSURE,
                    ["3"],
                    rules.STOT_CAT3_LIMIT_PCT,
                )
                terms.append(
                    Term(
                        component=component.name,
                        category="3",
                        concentration_pct=component.concentration_pct,
                        limit_pct=limit,
                        notes=(note, f"Cat 3 effect {effect_code}"),
                    )
                )
            if matched:
                continue
            # No Cat 3 classification: an Annex VI Cat 3 band makes the substance an
            # ingredient of the effect the band implies.
            band = component.effective_in(HazardClass.STOT_SINGLE_EXPOSURE, {"3"})
            if band is None or not band.from_scl or band.h_code != effect_code:
                continue
            terms.append(
                Term(
                    component=component.name,
                    category="3",
                    concentration_pct=component.concentration_pct,
                    limit_pct=band.limit_pct or rules.STOT_CAT3_LIMIT_PCT,
                    notes=(*band.notes, f"Cat 3 effect {effect_code}"),
                )
            )
        total = ratio_sum(terms)
        if total >= 1.0:
            hazards.append(
                MixtureHazard(
                    hazard_class=HazardClass.STOT_SINGLE_EXPOSURE,
                    category="3",
                    h_code=effect_code,
                    derivation=additive_derivation(rules.STOT_SE_CAT3_RULE, terms, total),
                    confidence="high",
                )
            )
    return Outcome(hazards=hazards)


def classify_stot_repeated_exposure(context: MixtureContext) -> Outcome:
    """Classify STOT repeated exposure (Ch. 3.9)."""
    hazard = _stot_bands(
        context,
        HazardClass.STOT_REPEATED_EXPOSURE,
        rules.STOT_RE_RULE,
        rules.STOT_RE_H_CODES,
    )
    return Outcome(hazards=[hazard] if hazard is not None else [])


# --------------------------------------------------------------------------------------
# Aspiration hazard — Ch. 3.10
# --------------------------------------------------------------------------------------


def classify_aspiration_hazard(context: MixtureContext) -> Outcome:
    """Classify aspiration hazard from the Cat 1 ingredient sum and the viscosity (Ch. 3.10)."""
    terms: list[Term] = []
    for component in context.components:
        found = component.effective_in(HazardClass.ASPIRATION_HAZARD, {"1"})
        if found is None:
            continue
        limit, notes = resolve_limit(
            component,
            found,
            HazardClass.ASPIRATION_HAZARD,
            ["1"],
            rules.ASPIRATION_SUM_LIMIT_PCT,
        )
        terms.append(
            Term(
                component=component.name,
                category=found.category,
                concentration_pct=component.concentration_pct,
                limit_pct=limit,
                notes=notes,
            )
        )

    total = ratio_sum(terms)
    if total < 1.0:
        return Outcome()

    viscosity = (
        context.test_data.kinematic_viscosity_mm2_s_40c if context.test_data is not None else None
    )
    gaps: list[DataGap] = []
    confidence: Confidence = "high"
    extra_notes: list[str] = []

    if viscosity is None:
        confidence = "medium"
        extra_notes.append(rules.ASPIRATION_VISCOSITY_ASSUMPTION)
        gaps.append(
            DataGap(
                field="kinematic_viscosity_mm2_s_40c",
                component=None,
                impact=(
                    "aspiration hazard was assigned without a measured viscosity, so the "
                    "classification may not apply"
                ),
                recommendation="measure the kinematic viscosity of the mixture at 40 C",
            )
        )
    elif viscosity > rules.ASPIRATION_VISCOSITY_LIMIT_MM2_S:
        return Outcome()
    else:
        extra_notes.append(
            f"measured kinematic viscosity {viscosity:g} mm2/s <= "
            f"{rules.ASPIRATION_VISCOSITY_LIMIT_MM2_S:g} mm2/s at 40 C"
        )

    derivation = additive_derivation(rules.ASPIRATION_RULE, terms, total)
    derivation = derivation.model_copy(
        update={"computation": f"{derivation.computation}; {'; '.join(extra_notes)}"}
    )
    return Outcome(
        hazards=[
            MixtureHazard(
                hazard_class=HazardClass.ASPIRATION_HAZARD,
                category="1",
                h_code=rules.ASPIRATION_H_CODE,
                derivation=derivation,
                confidence=confidence,
            )
        ],
        data_gaps=gaps,
    )


def flag_lactation_effects(context: MixtureContext) -> Outcome:
    """Report H362 ingredients, which this engine does not evaluate (Ch. 3.7)."""
    carriers = [
        component.name
        for component in context.components
        if any(
            classification.h_code.strip().upper() == rules.LACTATION_H_CODE
            for classification in (
                component.record.classifications if component.record is not None else []
            )
        )
    ]
    if not carriers:
        return Outcome()
    return Outcome(
        data_gaps=[
            DataGap(
                field=rules.LACTATION_H_CODE.lower(),
                component=", ".join(carriers),
                impact=rules.LACTATION_NOT_EVALUATED_NOTE,
                recommendation=(
                    "assess effects on or via lactation against UN GHS Rev.11 Table 3.7.2 and "
                    "add the statement to the label by hand if it applies"
                ),
            )
        ]
    )
