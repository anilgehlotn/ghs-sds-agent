"""The accessors behind the dashboard tiles, over a real committed run document.

The tiles read five figures out of a ``run_document`` event, and each of them is somewhere
different inside it: the verdict is on the event, the signal word and the H-codes are in
Section 2's classification block, the undetermined count is in the verification report and the
gaps are a list beside the document. Reading one of them from the wrong level is a silent
failure — it returns nothing and the tile quietly reads zero — so every one is pinned here
against ``examples/m3_hydrochloric_acid_10.json``, which is a real committed run.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from sds_agent.ui.data import (
    COMPARABLE_UNITS,
    classification_of,
    data_gap_count,
    dial_figure,
    dominant_unit,
    h_codes_of,
    margin_groups,
    margin_label,
    margin_unit_of,
    not_determined_count,
    signal_word_of,
    threshold_limit,
    tightest_margin,
)

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "m3_hydrochloric_acid_10.json"


@pytest.fixture
def event() -> dict[str, Any]:
    """A ``run_document`` event as the API sends one, around a committed run."""
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    return {
        "run_id": "r-1",
        "name": payload["name"],
        "status": payload["status"],
        "document": payload,
        "markdown": "# sheet",
    }


def test_the_classification_block_is_found_inside_section_2(event: dict[str, Any]) -> None:
    """Both the label and the hazards are read from where the engine wrote them."""
    block = classification_of(event)

    assert block["rule_pack"]
    assert block["hazards"]
    assert block["label"]["signal_word"] == "Warning"


def test_the_signal_word_comes_from_the_label(event: dict[str, Any]) -> None:
    """The word itself, not a word the UI chose."""
    assert signal_word_of(event) == "Warning"


def test_a_label_with_no_signal_word_gives_none_rather_than_a_blank() -> None:
    """``None`` is what makes the tile hatch; an empty string would print as nothing."""
    event = {"document": {"document": {"section_2": {"classification": {"label": {}}}}}}

    assert signal_word_of(event) is None


@pytest.mark.parametrize(
    "event",
    [
        {},
        {"document": {}},
        {"document": {"document": {}}},
        {"document": {"document": {"section_2": {}}}},
    ],
)
def test_a_document_without_a_classification_yields_nothing(event: dict[str, Any]) -> None:
    """Every level may be absent — a run that failed early has none of them."""
    assert classification_of(event) == {}
    assert signal_word_of(event) is None
    assert h_codes_of(event) == []
    assert not_determined_count(event) is None


def test_the_h_codes_are_the_ones_section_2_lists(event: dict[str, Any]) -> None:
    """The count on the tile is the length of this list."""
    assert h_codes_of(event) == ["H315", "H319", "H335"]


def test_the_undetermined_count_comes_from_the_verification_report(
    event: dict[str, Any],
) -> None:
    """The same number the Markdown banner prints."""
    assert not_determined_count(event) == 44


def test_the_data_gap_count_is_the_length_of_the_list_the_run_recorded(
    event: dict[str, Any],
) -> None:
    """This run recorded none, and that is a figure, not a missing one."""
    assert data_gap_count(event) == 0
    assert data_gap_count({"document": {"data_gaps": [{"field": "flash_point"}]}}) == 1


# ------------------------------------------------------------------------------------------
# Margins, one unit at a time
# ------------------------------------------------------------------------------------------

RATIO = "percent_of_threshold"
POINTS = "percentage_points"
ESTIMATE = "percent_of_estimate"

MIXED = [
    {"h_code": "H314", "margin_pct": 130.0, "margin_unit": RATIO, "inputs": [{"value": 5.0}]},
    {"h_code": "H317", "margin_pct": 0.4, "margin_unit": POINTS, "inputs": [{"value": 0.1}]},
    {"h_code": "H302", "margin_pct": 260.0, "margin_unit": ESTIMATE, "inputs": [{"value": 100.0}]},
    {"h_code": "H318", "margin_pct": None, "margin_unit": "not_applicable", "inputs": []},
]
"""One derivation in each unit the engine records, plus one with no margin at all."""


def test_a_row_with_no_number_counts_as_not_applicable_whatever_its_unit_says() -> None:
    """The two fields are kept in step by the model, but the UI does not depend on that."""
    assert margin_unit_of({"margin_pct": None, "margin_unit": RATIO}) == "not_applicable"
    assert margin_unit_of({"margin_pct": 1.0, "margin_unit": "furlongs"}) == "not_applicable"
    assert margin_unit_of(MIXED[0]) == RATIO


def test_margins_in_different_units_are_never_put_on_one_scale() -> None:
    """The heart of it: a group holds one unit, and its bars are scaled only within it.

    0.4 percentage points is not "tighter" than +130 % of threshold — they are different
    quantities — so the two must never share a scale or a ranking.
    """
    groups, missing = margin_groups(MIXED)

    assert [group.unit for group in groups] == [RATIO, POINTS, ESTIMATE]
    assert all(len(group.bars) == 1 for group in groups)
    for group in groups:
        assert {bar.unit for bar in group.bars} == {group.unit}
        assert group.full == pytest.approx(abs(group.bars[0].margin_pct))
    assert [bar.h_code for bar in missing] == ["H318"]


def test_a_group_is_scaled_against_its_own_largest_margin_only() -> None:
    """Full means the largest margin in that group, which the heading states."""
    rows = [
        {"h_code": "H314", "margin_pct": 60.0, "margin_unit": RATIO, "inputs": []},
        {"h_code": "H335", "margin_pct": 700.0, "margin_unit": RATIO, "inputs": []},
        {"h_code": "H370", "margin_pct": 0.4, "margin_unit": POINTS, "inputs": [{"value": 10.0}]},
    ]

    groups, _ = margin_groups(rows)
    ratio, points = groups

    assert ratio.full == pytest.approx(700.0)
    assert ratio.full_label == "+700 % of threshold"
    assert [round(bar.fraction, 4) for bar in ratio.bars] == [0.0857, 1.0]
    # The lone percentage-point bar fills its own group; it is not 0.4/700 of the other one.
    assert points.bars[0].fraction == pytest.approx(1.0)


def test_a_margin_of_zero_in_a_group_of_its_own_does_not_divide_by_zero() -> None:
    """A hazard sitting exactly on its cut-off is a real answer, not an error."""
    groups, _ = margin_groups(
        [{"h_code": "H370", "margin_pct": 0.0, "margin_unit": POINTS, "inputs": [{"value": 10.0}]}]
    )

    assert groups[0].full == 0.0
    assert groups[0].bars[0].fraction == 0.0


def test_rows_with_no_margin_are_skipped_from_every_group_and_every_ranking() -> None:
    """``not_applicable`` has nothing to be near and nothing to be scaled against."""
    groups, missing = margin_groups(MIXED)

    assert all("H318" not in [bar.h_code for bar in group.bars] for group in groups)
    assert [bar.fraction for bar in missing] == [None]
    for unit in COMPARABLE_UNITS:
        chosen = tightest_margin([MIXED[3]], unit=unit)
        assert chosen is None
    assert dominant_unit([MIXED[3]]) is None


def test_the_tightest_margin_is_sought_inside_one_named_unit() -> None:
    """Filtered by unit before anything is compared, so no cross-unit minimum can happen."""
    rows = [
        {"h_code": "H314", "margin_pct": 130.0, "margin_unit": RATIO, "inputs": []},
        {"h_code": "H400", "margin_pct": 300.0, "margin_unit": RATIO, "inputs": []},
        {"h_code": "H317", "margin_pct": 0.4, "margin_unit": POINTS, "inputs": [{"value": 0.1}]},
    ]

    # 0.4 is the smallest number present, and it is NOT the answer for this unit.
    assert tightest_margin(rows, unit=RATIO)["h_code"] == "H314"
    assert tightest_margin(rows, unit=POINTS)["h_code"] == "H317"
    assert tightest_margin(rows, unit=ESTIMATE) is None
    assert tightest_margin(rows, unit="not_applicable") is None


def test_the_unit_shown_is_the_one_most_derivations_use_and_ties_are_stable() -> None:
    """A dial has room for one figure, so the unit is chosen the same way every time."""
    ratio_heavy = [
        {"h_code": "H314", "margin_pct": 1.0, "margin_unit": RATIO, "inputs": []},
        {"h_code": "H400", "margin_pct": 2.0, "margin_unit": RATIO, "inputs": []},
        {"h_code": "H317", "margin_pct": 3.0, "margin_unit": POINTS, "inputs": []},
    ]
    tied = [
        {"h_code": "H317", "margin_pct": 3.0, "margin_unit": POINTS, "inputs": []},
        {"h_code": "H302", "margin_pct": 4.0, "margin_unit": ESTIMATE, "inputs": []},
    ]

    assert dominant_unit(ratio_heavy) == RATIO
    assert dominant_unit(tied) == POINTS, "ties go to the earlier declared unit"
    assert dominant_unit([]) is None


# ------------------------------------------------------------------------------------------
# The wording beside every figure
# ------------------------------------------------------------------------------------------


def test_every_label_names_its_hazard_and_the_unit_the_figure_is_in() -> None:
    """No figure anywhere on the page stands without its H-code and its unit in words."""
    labels = [margin_label(row) for row in MIXED]

    assert labels[0].startswith("H314 — ")
    assert "130 %" in labels[0] and "threshold this rule compares it against" in labels[0]
    assert labels[1] == "H317 — 0.4 percentage points above the 0.1 % w/w cut-off"
    assert labels[2].startswith("H302 — ") and "computed ATE_mix" in labels[2]
    assert labels[3] == (
        "H318 — this rule reaches its result without a numeric threshold, so it reports no margin"
    )
    for label, row in zip(labels, MIXED, strict=True):
        assert label.startswith(f"{row['h_code']} — ")


def test_a_percentage_point_margin_names_the_cut_off_it_was_measured_from() -> None:
    """The one unit whose threshold the response states unambiguously: the input's limit."""
    assert threshold_limit(MIXED[1]) == "0.1 % w/w"


@pytest.mark.parametrize(
    ("row", "why"),
    [
        (MIXED[0], "a summation rule's margin is not measured against one component's limit"),
        (MIXED[2], "the ATE cutoff is not the single number on the inputs"),
        (
            {
                "h_code": "H315",
                "margin_pct": 1.0,
                "margin_unit": POINTS,
                "inputs": [{"value": 1.0}, {"value": 3.0}],
            },
            "two limits do not single one out",
        ),
        ({"h_code": "H315", "margin_pct": 1.0, "margin_unit": POINTS, "inputs": []}, "no limit"),
    ],
)
def test_no_threshold_figure_is_printed_where_the_data_does_not_single_one_out(
    row: dict[str, Any], why: str
) -> None:
    """Better to name the threshold in words than to print a number that is not it."""
    assert threshold_limit(row) is None, why


def test_the_dial_figure_keeps_its_unit_even_where_a_sentence_would_not_fit() -> None:
    """Percentage points and per cent are told apart inside the dial, not only under it."""
    assert dial_figure(MIXED[0]) == "+130 %"
    assert dial_figure(MIXED[1]) == "+0 pp"
    assert dial_figure(MIXED[3]) == "—"


def test_the_committed_m3_run_is_one_group_with_no_rule_left_out(
    event: dict[str, Any],
) -> None:
    """Every hazard in this run is measured the same way, so there is one scale."""
    derivations = event["document"]["derivations"]
    groups, missing = margin_groups(derivations)

    assert len(groups) == 1 and groups[0].unit == RATIO
    assert [bar.h_code for bar in groups[0].bars] == ["H315", "H319", "H335"]
    assert missing == []


def test_the_committed_m4_run_is_the_one_the_screenshots_show() -> None:
    """The document behind docs/img: three summation margins and one rule with none."""
    payload = json.loads(
        (EXAMPLE.parent / "m4_sodium_hypochlorite_5.json").read_text(encoding="utf-8")
    )
    derivations = payload["derivations"]
    groups, missing = margin_groups(derivations)

    assert len(groups) == 1 and groups[0].unit == RATIO
    assert groups[0].full_label == "+300 % of threshold"
    assert [bar.h_code for bar in groups[0].bars] == ["H314", "H400", "H411"]
    assert [bar.h_code for bar in missing] == ["H318"]
    tightest = tightest_margin(derivations, unit=dominant_unit(derivations))
    assert tightest["h_code"] == "H314"
    assert margin_label(tightest) == (
        "H314 — the weighted sum sits 130 % above the threshold this rule compares it against"
    )
