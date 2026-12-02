"""The concentration what-if: rebalancing, bounds, and comparing two API answers.

The slider is the one place the UI holds a policy of its own — which component gives way when
another moves — so that policy is tested here. It still classifies nothing: the comparison
functions take two `/classify` responses and reshape them.
"""

import pytest

from sds_agent.ui import whatif
from sds_agent.ui.whatif import APPEARED, DISAPPEARED, UNCHANGED, Component

M4 = [
    Component("sodium hypochlorite", 10.0),
    Component("sodium hydroxide", 1.5),
    Component("oxidane", 88.5, display_name="water"),
]


def test_water_absorbs_the_difference_by_default() -> None:
    """It is what a formulator tops up with, and it carries no classification of its own."""
    assert whatif.default_absorber(M4, moving=0) == 2
    assert M4[2].label == "water"


def test_without_water_the_largest_other_component_absorbs_it() -> None:
    """The one with the most room to give."""
    components = [Component("ethanol", 70.0), Component("propan-2-ol", 20.0), Component("x", 10.0)]
    assert whatif.default_absorber(components, moving=2) == 0


def test_a_component_with_no_concentration_cannot_absorb_anything() -> None:
    """There is nothing to take from, and the API would refuse the result."""
    components = [Component("a", 50.0), Component("b", None)]
    assert whatif.default_absorber(components, moving=0) is None


def test_moving_one_component_keeps_the_total_at_100() -> None:
    """``MixtureInput`` refuses more than 100 %, so the UI must not send more."""
    moved = whatif.rebalance(M4, moving=0, value=4.0, absorber=2)
    assert moved[0].concentration_pct == 4.0
    assert moved[2].concentration_pct == 94.5
    assert whatif.total(moved) == 100.0


def test_raising_one_component_takes_it_off_the_absorber() -> None:
    """The same arithmetic in the other direction."""
    moved = whatif.rebalance(M4, moving=0, value=20.0, absorber=2)
    assert moved[2].concentration_pct == 78.5
    assert whatif.total(moved) == 100.0


def test_the_slider_stops_one_notch_short_of_removing_the_absorber() -> None:
    """``Component.concentration_pct`` is ``gt=0``, so 0 % is a request the API refuses.

    A component at 0 % is not a mixture containing none of it; it is a different mixture, and
    the UI must not decide that for the user. So both ends of the range stop at MIN_PCT.
    """
    low, high = whatif.slider_bounds(M4, moving=0, absorber=2)
    assert (low, high) == (whatif.MIN_PCT, 98.0), "10 % of its own plus 88.5 - 0.5 of water"
    moved = whatif.rebalance(M4, moving=0, value=high, absorber=2)
    assert moved[2].concentration_pct == whatif.MIN_PCT
    assert whatif.total(moved) == 100.0


def test_the_absorber_never_goes_to_zero() -> None:
    """Even asked for more than it has — the slider should not allow it, and this is the floor."""
    moved = whatif.rebalance(M4, moving=0, value=200.0, absorber=2)
    assert moved[2].concentration_pct == whatif.MIN_PCT


def test_the_bounds_collapse_when_nothing_can_absorb() -> None:
    """With no absorber the component cannot be raised at all."""
    assert whatif.slider_bounds(M4, moving=0, absorber=None) == (whatif.MIN_PCT, 10.0)


def test_rebalancing_rounds_away_floating_point_noise() -> None:
    """A mixture summing to 100.00000000000001 is refused by the model, tolerance or not."""
    components = [Component("a", 33.3), Component("b", 66.7)]
    moved = whatif.rebalance(components, moving=0, value=0.1, absorber=1)
    assert whatif.total(moved) == 100.0


def test_moving_a_component_to_where_it_already_is_changes_nothing() -> None:
    """The slider's first render must not perturb the mixture it is showing."""
    assert whatif.rebalance(M4, moving=0, value=10.0, absorber=2) == M4


def test_the_payload_is_what_the_api_takes() -> None:
    """Including the display name, which is what the sheet calls the component."""
    body = whatif.payload(M4)
    assert body["components"][2] == {
        "iupac_name": "oxidane",
        "concentration_pct": 88.5,
        "display_name": "water",
    }


def test_a_component_with_no_concentration_is_sent_without_one() -> None:
    """Not as a zero: the two mean different things, and L5 reports the difference."""
    body = whatif.payload([Component("a", None)])
    assert body["components"] == [{"iupac_name": "a"}]


def test_components_are_read_from_an_api_mixture_or_an_edited_table() -> None:
    """Both sources end up in the same shape."""
    found = whatif.from_payload(
        [
            {"iupac_name": "ethanol", "concentration_pct": "70"},
            {"iupac_name": "  ", "concentration_pct": 1},
            {"iupac_name": "oxidane", "concentration_pct": None},
        ]
    )
    assert [component.iupac_name for component in found] == ["ethanol", "oxidane"]
    assert found[0].concentration_pct == 70.0
    assert found[1].concentration_pct is None


# ------------------------------------------------------------------------------------------
# Comparing two answers
# ------------------------------------------------------------------------------------------


def classify_response(codes: list[str]) -> dict:
    """A ``/classify`` response carrying just the H-codes and their margins."""
    return {
        "classification": {"hazards": [{"h_code": code} for code in codes]},
        "derivations": [
            {"h_code": code, "margin_pct": 130.0, "margin_unit": "percent_of_threshold"}
            for code in codes
        ],
    }


def test_a_hazard_that_appears_and_one_that_goes_are_both_flagged() -> None:
    """Which is the whole question a what-if slider is asked."""
    changes = whatif.compare_codes(["H314", "H318", "H400"], ["H315", "H318", "H400"])
    states = {change.h_code: change.state for change in changes}
    assert states == {
        "H314": DISAPPEARED,
        "H315": APPEARED,
        "H318": UNCHANGED,
        "H400": UNCHANGED,
    }
    assert [change.icon for change in changes if change.state == APPEARED] == ["🆕"]


def test_the_codes_and_margins_are_read_off_the_api_response() -> None:
    """The UI computes neither."""
    response = classify_response(["H314", "H400"])
    assert whatif.codes_of(response) == ["H314", "H400"]
    assert whatif.margins_of(response)["H314"] == "+130 % of threshold"


def test_an_empty_classification_compares_cleanly() -> None:
    """A mixture diluted until nothing is classified is a result, not an error."""
    assert whatif.codes_of(classify_response([])) == []
    changes = whatif.compare_codes(["H314"], [])
    assert [change.state for change in changes] == [DISAPPEARED]


@pytest.mark.parametrize("value", [0.5, 2.5, 10.0, 98.0])
def test_every_slider_position_produces_a_mixture_the_api_would_accept(value: float) -> None:
    """Totalling 100 %, every concentration above 0, every component still named.

    The real constraint, as the model states it: ``concentration_pct`` is ``gt=0, le=100`` and
    the concentrations may not sum above 100. A slider position that broke either would be a
    422 in the user's face.
    """
    from sds_agent.models import MixtureInput

    moved = whatif.rebalance(M4, moving=0, value=value, absorber=2)
    assert whatif.total(moved) == 100.0
    assert all((component.concentration_pct or 0) > 0 for component in moved)
    assert len(moved) == len(M4)
    MixtureInput.model_validate(whatif.payload(moved)), "the model itself accepts it"


# ------------------------------------------------------------------------------------------
# The sweep
# ------------------------------------------------------------------------------------------


def test_the_sweep_finds_where_a_hazard_switches() -> None:
    """One classification per step; the switch is where two consecutive answers differ.

    The stand-in classifier here stands for the API: H314 above 5 % of the moving component,
    nothing below it. What is being tested is the bracketing, not the chemistry.
    """

    def classify(mixture: dict) -> dict:
        """Classify H314 once the first component reaches 5 %."""
        value = mixture["components"][0]["concentration_pct"]
        return classify_response(["H314"] if value >= 5.0 else [])

    points, switches = whatif.sweep(
        classify, M4, moving=0, absorber=2, low=0.0, high=10.0, step=1.0
    )

    assert len(points) == 11, "0 to 10 inclusive, in steps of 1"
    assert [(point.h_code, point.state, point.at_pct) for point in switches] == [
        ("H314", APPEARED, 5.0)
    ]
    assert switches[0].previous_pct == 4.0, "the bracket the switch sits in"


def test_the_sweep_reports_both_directions() -> None:
    """A hazard can go as well as arrive — a dilution turns one off and may turn another on."""

    def classify(mixture: dict) -> dict:
        """H314 below 5 %, H315 at or above it."""
        value = mixture["components"][0]["concentration_pct"]
        return classify_response(["H315"] if value >= 5.0 else ["H314"])

    _, switches = whatif.sweep(classify, M4, moving=0, absorber=2, low=0.0, high=6.0, step=1.0)
    states = {(point.h_code, point.state) for point in switches}
    assert states == {("H315", APPEARED), ("H314", DISAPPEARED)}


def test_a_sweep_over_a_flat_range_finds_nothing() -> None:
    """And says so, rather than inventing a threshold."""

    def classify(mixture: dict) -> dict:
        """The same answer everywhere."""
        return classify_response(["H314"])

    points, switches = whatif.sweep(classify, M4, moving=0, absorber=2, low=0.0, high=2.0, step=1.0)
    assert switches == []
    assert len(points) == 3
