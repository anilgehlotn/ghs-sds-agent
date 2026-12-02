"""Turning mixture components into the per-ingredient terms the rules work with."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from sds_agent.models import (
    AcuteToxicityEstimate,
    Component,
    DataGap,
    Derivation,
    DerivationInput,
    ExposureRoute,
    HazardClass,
    HazardClassification,
    MFactor,
    MixtureHazard,
    SpecificConcentrationLimit,
    SubstanceRecord,
)
from sds_agent.rule_engine import rules
from sds_agent.rule_engine.inputs import MixtureTestData
from sds_agent.rule_engine.rules import Rule


def normalise_category(category: str) -> str:
    """Normalise a category label for comparison, e.g. ``" 1b "`` to ``"1B"``."""
    return category.strip().upper()


def severity_key(category: str) -> tuple[int, str]:
    """Sort key where the more severe category compares smaller: ``1A < 1B < 2``."""
    normalised = normalise_category(category)
    digits = "".join(ch for ch in normalised if ch.isdigit())
    letters = "".join(ch for ch in normalised if ch.isalpha())
    return (int(digits) if digits else 99, letters)


def most_severe(categories: Iterable[str]) -> str | None:
    """Return the most severe of the given categories, or None if there are none."""
    ordered = sorted(categories, key=severity_key)
    return ordered[0] if ordered else None


@dataclass(frozen=True)
class EffectiveClassification:
    """How a component counts as an ingredient of one hazard class.

    Either the substance carries the classification itself, or an Annex VI specific
    concentration limit names a class it is not classified for, which is a statement about
    mixtures and is treated as making it an ingredient of that class.
    """

    category: str
    h_code: str
    from_scl: bool = False
    limit_pct: float | None = None
    """The band's lower bound, which is the limit to use when ``from_scl`` is set."""

    @property
    def notes(self) -> tuple[str, ...]:
        """The limit notes this basis contributes to a derivation."""
        if not self.from_scl:
            return ()
        limit = f"limit {self.limit_pct:g}% from the substance SCL band"
        return (limit, rules.SCL_BAND_NOTE)


@dataclass(frozen=True)
class ComponentData:
    """One mixture component paired with the substance data resolved for it."""

    key: str
    """The component's IUPAC name, as supplied."""

    name: str
    """The name to show in a derivation: the display name when there is one."""

    concentration_pct: float
    record: SubstanceRecord | None

    @property
    def is_unknown(self) -> bool:
        """True when nothing is known about this component's hazards."""
        return self.record is None or not self.record.resolved

    def classifications(self, hazard_class: HazardClass) -> list[HazardClassification]:
        """Every classification this component carries for one hazard class."""
        if self.record is None:
            return []
        return [c for c in self.record.classifications if c.hazard_class == hazard_class]

    def classification_in(
        self, hazard_class: HazardClass, categories: Iterable[str]
    ) -> HazardClassification | None:
        """The most severe classification whose category is in ``categories``."""
        wanted = {normalise_category(c) for c in categories}
        matches = [
            c
            for c in self.classifications(hazard_class)
            if normalise_category(c.category) in wanted
        ]
        if not matches:
            return None
        return sorted(matches, key=lambda c: severity_key(c.category))[0]

    def scl(
        self, hazard_class: HazardClass, categories: Sequence[str]
    ) -> SpecificConcentrationLimit | None:
        """The substance-specific concentration limit for the first matching category."""
        if self.record is None:
            return None
        for category in categories:
            wanted = normalise_category(category)
            for limit in self.record.specific_concentration_limits:
                if (
                    limit.hazard_class == hazard_class
                    and normalise_category(limit.category) == wanted
                ):
                    return limit
        return None

    def m_factor(self, hazard_class: HazardClass) -> MFactor | None:
        """The M-factor for an aquatic hazard class, if the substance has one."""
        if self.record is None:
            return None
        for m_factor in self.record.m_factors:
            if m_factor.hazard_class == hazard_class:
                return m_factor
        return None

    def ate(self, route: ExposureRoute) -> AcuteToxicityEstimate | None:
        """The measured acute toxicity estimate for one route, if there is one."""
        if self.record is None:
            return None
        for estimate in self.record.acute_toxicity_estimates:
            if estimate.route == route:
                return estimate
        return None

    def scl_band(
        self, hazard_class: HazardClass, categories: Iterable[str]
    ) -> SpecificConcentrationLimit | None:
        """The most severe SCL band for a class the substance is NOT classified for.

        Returns None when the substance carries any classification for the class, so a band on
        a class it is classified for keeps being used as a limit override rather than becoming
        a classification of its own.
        """
        if self.record is None or self.classifications(hazard_class):
            return None
        wanted = {normalise_category(c) for c in categories}
        bands = [
            limit
            for limit in self.record.specific_concentration_limits
            if limit.hazard_class == hazard_class and normalise_category(limit.category) in wanted
        ]
        if not bands:
            return None
        return sorted(bands, key=lambda limit: severity_key(limit.category))[0]

    def effective_in(
        self, hazard_class: HazardClass, categories: Iterable[str]
    ) -> EffectiveClassification | None:
        """How this component counts toward one hazard class and set of categories.

        A real classification wins. Failing that, an Annex VI SCL band for a class the
        substance is not classified for makes it an ingredient of that class.
        """
        wanted = list(categories)
        found = self.classification_in(hazard_class, wanted)
        if found is not None:
            return EffectiveClassification(
                category=normalise_category(found.category), h_code=found.h_code
            )

        band = self.scl_band(hazard_class, wanted)
        if band is None:
            return None
        category = normalise_category(band.category)
        h_code = rules.scl_band_h_code(hazard_class, category)
        if h_code is None:
            return None
        return EffectiveClassification(
            category=category, h_code=h_code, from_scl=True, limit_pct=band.lower_pct
        )

    @property
    def physical_state(self) -> str | None:
        """The substance's physical state, when known."""
        if self.record is None:
            return None
        return self.record.properties.physical_state


@dataclass(frozen=True)
class MixtureContext:
    """Everything the rules need about one mixture."""

    components: list[ComponentData]
    test_data: MixtureTestData | None = None

    def above(self, cutoff_pct: float) -> list[ComponentData]:
        """Components at or above a relevance cut-off."""
        return [c for c in self.components if c.concentration_pct >= cutoff_pct]


def build_context(
    components: Sequence[Component],
    substances: dict[str, SubstanceRecord],
    test_data: MixtureTestData | None = None,
) -> tuple[MixtureContext, list[DataGap]]:
    """Pair each component with its substance record.

    Components without a concentration are excluded from every calculation, and components with
    no record or an unresolved record are kept but treated as being of unknown hazard. Both
    produce a data gap.
    """
    lookup = {key.strip().casefold(): record for key, record in substances.items()}
    paired: list[ComponentData] = []
    gaps: list[DataGap] = []

    for component in components:
        name = component.display_name or component.iupac_name
        record = lookup.get(component.iupac_name.strip().casefold())

        if component.concentration_pct is None:
            gaps.append(
                DataGap(
                    field="concentration_pct",
                    component=name,
                    impact=(
                        "the component is excluded from every concentration-based rule, so the "
                        "mixture may be under-classified"
                    ),
                    recommendation="supply the component's concentration in % w/w",
                )
            )
            continue

        if record is None:
            gaps.append(
                DataGap(
                    field="substance_record",
                    component=name,
                    impact=(
                        "no substance data was resolved, so the component is treated as being "
                        "of unknown hazard"
                    ),
                    recommendation=(
                        "resolve the substance, or add it to the curated data file with sources"
                    ),
                )
            )
        elif not record.resolved:
            gaps.append(
                DataGap(
                    field="resolved",
                    component=name,
                    impact=(
                        "the substance could not be resolved, so the component is treated as "
                        "being of unknown hazard"
                    ),
                    recommendation=(
                        "check the IUPAC name, or add the substance to the curated data file"
                    ),
                )
            )

        paired.append(
            ComponentData(
                key=component.iupac_name,
                name=name,
                concentration_pct=component.concentration_pct,
                record=record,
            )
        )

    return MixtureContext(components=paired, test_data=test_data), gaps


@dataclass(frozen=True)
class Term:
    """One ingredient's contribution to a rule.

    ``ratio`` is the ingredient's concentration divided by the limit that applies to it, times
    any weight the rule gives it (an M-factor, or the 10x/100x weights of the aquatic tables).
    """

    component: str
    category: str | None
    concentration_pct: float
    limit_pct: float
    weight: float = 1.0
    value: float | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ratio(self) -> float:
        """The ingredient's share of the threshold."""
        return self.weight * self.concentration_pct / self.limit_pct

    @property
    def note(self) -> str | None:
        """The notes joined into one string, or None when there are none."""
        return "; ".join(self.notes) if self.notes else None

    def as_input(self) -> DerivationInput:
        """The audit-trail record for this contribution."""
        return DerivationInput(
            component=self.component,
            category=self.category,
            concentration_pct=self.concentration_pct,
            value=self.value if self.value is not None else self.limit_pct,
            note=self.note,
        )


def resolve_limit(
    component: ComponentData,
    basis: EffectiveClassification,
    hazard_class: HazardClass,
    scl_categories: Sequence[str],
    generic_limit_pct: float,
) -> tuple[float, tuple[str, ...]]:
    """The limit for one ingredient, whichever basis it counts on.

    An ingredient counting through an SCL band uses that band's lower bound. Otherwise the
    substance's SCL for the target category wins, and failing that the generic limit.
    """
    if basis.from_scl and basis.limit_pct is not None:
        return basis.limit_pct, basis.notes
    limit, note = limit_for(component, hazard_class, scl_categories, generic_limit_pct)
    return limit, (note,)


def limit_for(
    component: ComponentData,
    hazard_class: HazardClass,
    scl_categories: Sequence[str],
    generic_limit_pct: float,
) -> tuple[float, str]:
    """Resolve the limit for one ingredient: its SCL when it has one, else the generic limit.

    Returns the limit and a note saying where it came from.
    """
    scl = component.scl(hazard_class, scl_categories)
    if scl is not None:
        return scl.lower_pct, f"limit {scl.lower_pct:g}% from the substance SCL"
    return generic_limit_pct, f"limit {generic_limit_pct:g}% generic"


def ratio_sum(terms: Iterable[Term]) -> float:
    """The additivity sum: classified when it reaches 1."""
    return sum(term.ratio for term in terms)


def format_ratio_sum(terms: Sequence[Term], total: float, *, threshold: float = 1.0) -> str:
    """Render an additivity sum with the actual numbers in it."""
    parts = []
    for term in terms:
        weight = f"{term.weight:g} x " if term.weight != 1.0 else ""
        parts.append(f"{weight}{term.concentration_pct:g}%/{term.limit_pct:g}% [{term.component}]")
    comparison = ">=" if total >= threshold else "<"
    return f"sum({' + '.join(parts)}) = {total:.3f} {comparison} {threshold:g}"


def additive_derivation(
    rule: Rule,
    terms: Sequence[Term],
    total: float,
    *,
    extra_inputs: Sequence[DerivationInput] = (),
) -> Derivation:
    """Build the derivation for an additive rule, with its margin above the threshold.

    The margin is a percentage of the threshold: the sum is compared with 1, so 2.300 is 130 %
    above it.
    """
    return Derivation(
        rule_id=rule.rule_id,
        inputs=[term.as_input() for term in terms] + list(extra_inputs),
        computation=format_ratio_sum(terms, total),
        citation=rule.citation,
        margin_pct=(total - 1.0) * 100.0,
        margin_unit="percent_of_threshold",
    )


def single_ingredient_derivation(rule: Rule, term: Term) -> Derivation:
    """Build the derivation for a non-additive rule, with the deciding ingredient's margin.

    The margin is in percentage points w/w, not a percentage of the limit: 10 % against a 5 %
    limit is +5, which is the quantity a reformulation would move.
    """
    comparison = ">=" if term.concentration_pct >= term.limit_pct else "<"
    category = f" (Cat {term.category})" if term.category else ""
    return Derivation(
        rule_id=rule.rule_id,
        inputs=[term.as_input()],
        computation=(
            f"{term.concentration_pct:g}% [{term.component}]{category} "
            f"{comparison} {term.limit_pct:g}%"
        ),
        citation=rule.citation,
        margin_pct=term.concentration_pct - term.limit_pct,
        margin_unit="percentage_points",
    )


@dataclass(frozen=True)
class Outcome:
    """What one hazard-class rule concluded."""

    hazards: list[MixtureHazard] = field(default_factory=list)
    data_gaps: list[DataGap] = field(default_factory=list)


def carry_h_code(h_code: str | None, base_code: str) -> str:
    """Keep a component's own H-code when it is a suffixed form of the mixture-level code.

    ``H360FD`` is carried through where the base code is ``H360``; anything else falls back to
    the base code for the category.
    """
    if not h_code:
        return base_code
    code = h_code.strip()
    return code if code.startswith(base_code) else base_code
