"""The comparison and the categorisation: the two things the evaluation's numbers rest on.

Small fixtures throughout. The six real mixtures are one integration test; what is checked
here is the arithmetic and the lookup, which do not need a document to exercise.
"""

import pytest
from pydantic import ValidationError

from sds_agent.evaluation import (
    MismatchCatalog,
    MismatchEntry,
    MixtureResult,
    categorise,
    compare_h_codes,
    load_categories,
)
from sds_agent.evaluation.runner import (
    LabelComparison,
    StatementComparison,
    VerificationSummary,
    totals_of,
)


def result(mixture_id: str, expected: list[str], ours: list[str]) -> MixtureResult:
    """One mixture result carrying nothing but a classification comparison."""
    return MixtureResult(
        id=mixture_id,
        classification=compare_h_codes(expected, ours),
        label=LabelComparison(),
        p_statements=StatementComparison(),
        verification=VerificationSummary(status="approved", deterministic_passed=True),
    )


# ------------------------------------------------------------------------------------------
# Comparing H-codes
# ------------------------------------------------------------------------------------------


def test_matched_missing_and_extra_partition_the_two_sets() -> None:
    """Every code lands in exactly one bucket, and the buckets reconstruct both inputs."""
    comparison = compare_h_codes(["H225", "H319", "H315"], ["H225", "H315", "H290"])

    assert comparison.matched == ["H225", "H315"]
    assert comparison.missing == ["H319"]
    assert comparison.extra == ["H290"]
    assert set(comparison.matched) | set(comparison.missing) == set(comparison.expected)
    assert set(comparison.matched) | set(comparison.extra) == set(comparison.ours)


def test_a_code_appearing_twice_counts_once() -> None:
    """H318 can be both implied and derived; it is still one claim about the mixture."""
    comparison = compare_h_codes(["H314", "H318"], ["H314", "H318", "H318"])

    assert comparison.ours == ["H314", "H318"]
    assert comparison.matched == ["H314", "H318"]
    assert comparison.extra == []


def test_the_order_is_stable_whatever_order_the_codes_arrive_in() -> None:
    """The report is diffable, so two runs of one mixture must read identically."""
    first = compare_h_codes(["H319", "H225"], ["H315", "H225"])
    second = compare_h_codes(["H225", "H319"], ["H225", "H315"])
    assert first == second


@pytest.mark.parametrize(
    ("expected", "ours", "recall", "precision"),
    [
        (["H225", "H319"], ["H225"], 0.5, 1.0),
        (["H225"], ["H225", "H290"], 1.0, 0.5),
        ([], ["H225"], None, 0.0),
        (["H225"], [], 0.0, None),
    ],
)
def test_recall_and_precision_are_both_reported(
    expected: list[str], ours: list[str], recall: float | None, precision: float | None
) -> None:
    """Recall alone would hide over-classification, which is the error that mislabels a drum."""
    comparison = compare_h_codes(expected, ours)
    assert comparison.recall == recall
    assert comparison.precision == precision


def test_nothing_expected_and_nothing_produced_is_not_a_division() -> None:
    """A mixture with no classification either way scores neither 0 nor 100 %."""
    comparison = compare_h_codes([], [])
    assert comparison.recall is None
    assert comparison.precision is None


def test_totals_add_up_across_mixtures() -> None:
    """The headline figure is a sum of per-mixture counts, not a separate calculation."""
    totals = totals_of(
        [
            result("a", ["H225", "H319"], ["H225"]),
            result("b", ["H314"], ["H314", "H290"]),
        ]
    )

    assert (totals.mixtures, totals.expected, totals.ours) == (2, 3, 3)
    assert (totals.matched, totals.missing, totals.extra) == (2, 1, 1)
    assert totals.recall == pytest.approx(2 / 3)
    assert totals.precision == pytest.approx(2 / 3)


# ------------------------------------------------------------------------------------------
# Categorising the mismatches
# ------------------------------------------------------------------------------------------


def entry(mixture: str, h_code: str, direction: str, **overrides: object) -> MismatchEntry:
    """One catalogue entry with the required reason and evidence."""
    values: dict[str, object] = {
        "mixture": mixture,
        "h_code": h_code,
        "direction": direction,
        "category": "data_gap",
        "reason": "the datum that would settle this is not in any source we hold",
        "evidence": ["Annex VI row carries no such entry"],
    }
    values.update(overrides)
    return MismatchEntry.model_validate(values)


def test_a_mismatch_takes_the_category_the_file_gives_it() -> None:
    """The categories are data. The runner looks them up and never decides one."""
    catalog = MismatchCatalog(
        entries=[entry("m1", "H319", "missing", category="supplier_self_classification")]
    )
    report = categorise([result("m1", ["H225", "H319"], ["H225"])], catalog)

    assert [(item.h_code, item.category) for item in report.mismatches] == [
        ("H319", "supplier_self_classification")
    ]
    assert report.by_category == {"supplier_self_classification": 1}
    assert report.uncategorised == []


def test_a_mismatch_with_no_entry_is_reported_as_uncategorised() -> None:
    """Silence is not a category. An unexplained miss has to be visible as unexplained."""
    report = categorise([result("m1", ["H225", "H319"], ["H225"])], MismatchCatalog())

    assert [item.category for item in report.mismatches] == ["uncategorised"]
    assert len(report.uncategorised) == 1
    assert report.uncategorised[0].reason == ""
    assert report.by_category == {"uncategorised": 1}


def test_an_entry_that_explains_nothing_is_reported_as_stale() -> None:
    """The engine, the data or the ground truth moved and the explanation did not."""
    catalog = MismatchCatalog(
        entries=[
            entry("m1", "H319", "missing"),
            entry("m1", "H290", "missing", category="engine_error"),
        ]
    )
    report = categorise([result("m1", ["H225", "H319"], ["H225"])], catalog)

    assert len(report.mismatches) == 1
    assert report.stale_entries == [
        {"mixture": "m1", "h_code": "H290", "direction": "missing", "category": "engine_error"}
    ]


def test_direction_is_part_of_the_key() -> None:
    """A code missing from one mixture and extra in another are different facts."""
    catalog = MismatchCatalog(entries=[entry("m2", "H225", "extra", category="method_difference")])
    report = categorise(
        [result("m2", ["H226"], ["H225"])],
        catalog,
    )

    found = {(item.h_code, item.direction): item.category for item in report.mismatches}
    assert found == {("H226", "missing"): "uncategorised", ("H225", "extra"): "method_difference"}


def test_unreviewed_entries_are_counted_rather_than_trusted() -> None:
    """A draft categorisation is still a draft when it reaches the report."""
    catalog = MismatchCatalog(
        entries=[
            entry("m1", "H319", "missing", reviewed=False),
            entry(
                "m2",
                "H290",
                "missing",
                reviewed=True,
                reviewed_by="project owner",
                reviewed_on="2026-12-03",
            ),
        ]
    )
    report = categorise(
        [result("m1", ["H319"], []), result("m2", ["H290"], [])],
        catalog,
    )

    assert len(report.unreviewed) == 1
    assert report.unreviewed[0].mixture == "m1"


# ------------------------------------------------------------------------------------------
# The file itself
# ------------------------------------------------------------------------------------------


def test_an_entry_needs_a_reason_and_evidence() -> None:
    """An entry with neither is an opinion, and the model refuses one."""
    with pytest.raises(ValidationError):
        entry("m1", "H319", "missing", evidence=[])
    with pytest.raises(ValidationError):
        entry("m1", "H319", "missing", reason="dunno")


def test_the_category_has_to_be_one_of_the_five() -> None:
    """A free-text category would make the headline table meaningless."""
    with pytest.raises(ValidationError):
        entry("m1", "H319", "missing", category="probably_fine")


def test_the_file_may_not_explain_one_mismatch_twice() -> None:
    """Two entries for one key would mean the file disagrees with itself."""
    with pytest.raises(ValidationError):
        MismatchCatalog(entries=[entry("m1", "H319", "missing"), entry("m1", "H319", "missing")])


def test_a_missing_file_is_an_empty_catalogue(tmp_path: object) -> None:
    """Which makes every mismatch uncategorised — the truth about a repo without the file."""
    catalog = load_categories(tmp_path / "nothing.yaml")  # type: ignore[operator]
    assert catalog.entries == []


def test_the_committed_file_loads_and_every_entry_is_attributed() -> None:
    """The real file: every entry parses, carries evidence, and says who signed it off.

    #16 drafted these with ``reviewed: false``; the project owner reviewed all twelve on
    2026-12-03, which is what the attribution records. An entry that went back to being a
    draft would be fine — the report counts drafts — but an unattributed sign-off would not.
    """
    catalog = load_categories()
    assert catalog.entries, "the committed categorisation should not be empty"
    for item in catalog.entries:
        assert item.evidence, item.key
        assert len(item.reason) > 40, item.key
        if item.reviewed:
            assert item.reviewed_by, item.key
            assert item.reviewed_on, item.key


def test_a_reviewed_entry_has_to_say_who_reviewed_it() -> None:
    """The categories decide how the headline reads; a reader should know whose call it was."""
    with pytest.raises(ValidationError, match="reviewed_by"):
        entry("m1", "H319", "missing", reviewed=True)
    assert entry(
        "m1", "H319", "missing", reviewed=True, reviewed_by="someone", reviewed_on="2026-12-03"
    ).reviewed
