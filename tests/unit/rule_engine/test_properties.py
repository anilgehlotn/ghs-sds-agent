"""Property-based checks on the engine's monotonicity."""

from hypothesis import given, settings
from hypothesis import strategies as st

from sds_agent.models import HazardClass, SubstanceRecord
from sds_agent.rule_engine import classify_hazards
from tests.unit.rule_engine.conftest import classification, mixture, record, scl

SEVERITY_ORDER = ["2", "1C", "1B", "1A"]
"""Least to most severe, for the skin hazard class."""


def skin_severity(result) -> int:
    """How severe the skin result is: 0 for none, higher for a worse category."""
    found = [h for h in result.hazards if h.hazard_class == HazardClass.SKIN_CORROSION_IRRITATION]
    if not found:
        return 0
    return SEVERITY_ORDER.index(found[0].category) + 1


@settings(max_examples=200, deadline=None)
@given(
    lower=st.floats(min_value=0.5, max_value=99.0),
    delta=st.floats(min_value=0.01, max_value=50.0),
)
def test_more_hazardous_ingredient_never_lowers_severity(lower: float, delta: float) -> None:
    """Raising one hazardous ingredient, with water making up the rest, cannot help.

    The mixture is the hazardous substance plus water, so increasing the hazardous share always
    scales the other component down.
    """
    higher = min(lower + delta, 99.0)
    substance = record(
        "skin-corr-1b",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314")],
    )
    water_record = record("oxidane")
    substances = {"skin-corr-1b": substance, "oxidane": water_record}

    at_lower = classify_hazards(
        mixture(("skin-corr-1b", lower), ("oxidane", 100.0 - lower)), substances
    )
    at_higher = classify_hazards(
        mixture(("skin-corr-1b", higher), ("oxidane", 100.0 - higher)), substances
    )
    assert skin_severity(at_higher) >= skin_severity(at_lower)


@settings(max_examples=200, deadline=None)
@given(
    lower=st.floats(min_value=0.5, max_value=99.0),
    delta=st.floats(min_value=0.01, max_value=50.0),
)
def test_monotonic_with_specific_concentration_limits(lower: float, delta: float) -> None:
    """The same holds for a substance whose SCLs move both thresholds."""
    higher = min(lower + delta, 99.0)
    substance = record(
        "chlorane",
        classifications=[classification(HazardClass.SKIN_CORROSION_IRRITATION, "1B", "H314")],
        scls=[
            scl(HazardClass.SKIN_CORROSION_IRRITATION, "1B", 25.0),
            scl(HazardClass.SKIN_CORROSION_IRRITATION, "2", 10.0),
        ],
    )
    substances = {"chlorane": substance, "oxidane": record("oxidane")}

    at_lower = classify_hazards(
        mixture(("chlorane", lower), ("oxidane", 100.0 - lower)), substances
    )
    at_higher = classify_hazards(
        mixture(("chlorane", higher), ("oxidane", 100.0 - higher)), substances
    )
    assert skin_severity(at_higher) >= skin_severity(at_lower)


@settings(max_examples=100, deadline=None)
@given(concentration=st.floats(min_value=0.0001, max_value=100.0))
def test_aquatic_margin_tracks_the_threshold(concentration: float) -> None:
    """A classified aquatic result always reports a margin at or above zero."""
    substance = record(
        "aquatic-1",
        classifications=[classification(HazardClass.AQUATIC_ACUTE, "1", "H400")],
    )
    result = classify_hazards(mixture(("aquatic-1", concentration)), {"aquatic-1": substance})
    for hazard in result.hazards:
        if hazard.hazard_class is HazardClass.AQUATIC_ACUTE:
            assert hazard.derivation.margin_pct is not None
            assert hazard.derivation.margin_pct >= -1e-9


@settings(max_examples=100, deadline=None)
@given(concentration=st.floats(min_value=0.5, max_value=100.0))
def test_results_are_deterministic(concentration: float) -> None:
    """The same input classified twice gives the same output."""
    substance: SubstanceRecord = record(
        "carc-1b",
        classifications=[classification(HazardClass.CARCINOGENICITY, "1B", "H350")],
    )
    components = mixture(("carc-1b", concentration))
    first = classify_hazards(components, {"carc-1b": substance})
    second = classify_hazards(components, {"carc-1b": substance})
    assert first == second
