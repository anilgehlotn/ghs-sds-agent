"""The UI's logic, tested without Streamlit: SSE parsing, progress, the banner, the rows.

Everything here is a plain function over what the API returns. The UI classifies nothing, so
there is nothing to test about its arithmetic — what there is to test is whether it reshapes
the API's answer faithfully, and whether it survives a stream that arrives in pieces.
"""

import json
from typing import Any

import pytest

from sds_agent.ui.data import (
    DOCUMENT_EVENT,
    RunProgress,
    SseDecoder,
    banner_for,
    check_rows,
    component_warnings,
    document_payload,
    gap_rows,
    hazard_views,
    input_rows,
    issue_rows,
    parse_frame,
    verification_of,
)


def frame(name: str, payload: dict[str, Any]) -> str:
    """One SSE message, as the API writes it."""
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


def node_event(kind: str, node: str, **extra: Any) -> dict[str, Any]:
    """One progress event, in the shape StreamEvent serialises to."""
    return {
        "type": kind,
        "node": node,
        "section": extra.pop("section", None),
        "message": extra.pop("message", f"{node} {kind}"),
        "timestamp": "2026-12-03T10:00:00Z",
        "data": extra,
    }


# ------------------------------------------------------------------------------------------
# SSE parsing
# ------------------------------------------------------------------------------------------


def test_one_chunk_with_several_events_yields_them_all() -> None:
    """The server writes a frame per event; a read can carry any number of them."""
    decoder = SseDecoder()
    events = decoder.feed(
        frame("run_started", {"type": "run_started"})
        + frame("node_started", node_event("node_started", "classify"))
    )
    assert [name for name, _ in events] == ["run_started", "node_started"]


def test_an_event_split_across_chunks_is_held_until_it_is_whole() -> None:
    """A chunk boundary has nothing to do with a message boundary.

    The document event is tens of kilobytes and always arrives in several reads; parsing half
    of it would lose the finished sheet.
    """
    whole = frame("run_document", {"run_id": "abc", "markdown": "# Sheet"})
    decoder = SseDecoder()
    cut = len(whole) // 2

    assert decoder.feed(whole[:cut]) == [], "nothing is dispatched until the blank line"
    events = decoder.feed(whole[cut:])
    assert [name for name, _ in events] == ["run_document"]
    assert events[0][1]["run_id"] == "abc"


def test_a_keepalive_comment_is_discarded() -> None:
    """The protocol's own no-op. It must not look like an event."""
    decoder = SseDecoder()
    assert decoder.feed(": keep-alive\n\n") == []
    assert decoder.feed(frame("run_finished", {"type": "run_finished"})) != []


def test_a_malformed_frame_does_not_lose_the_run() -> None:
    """A UI that raised on one bad frame would drop the run it was watching."""
    decoder = SseDecoder()
    events = decoder.feed(
        "event: broken\ndata: {not json\n\n" + frame("run_finished", {"type": "run_finished"})
    )
    assert [name for name, _ in events] == ["run_finished"]


def test_a_frame_with_no_event_line_falls_back_to_its_type() -> None:
    """``data`` alone is legal SSE, and every payload carries its own type."""
    found = parse_frame('data: {"type": "retry", "node": "tox_eco_reg"}')
    assert found is not None
    assert found[0] == "retry"


# ------------------------------------------------------------------------------------------
# Progress
# ------------------------------------------------------------------------------------------


def test_a_node_moves_from_running_to_done() -> None:
    """One row per step, which is what the progress table is."""
    progress = RunProgress()
    progress.apply("node_started", node_event("node_started", "classify"))
    assert progress.nodes["classify"].state == "running"
    progress.apply("node_finished", node_event("node_finished", "classify"))
    assert progress.nodes["classify"].state == "done"
    assert progress.rows()[0]["step"] == "classify"


def test_a_retry_and_a_validation_failure_are_both_visible() -> None:
    """A run that retried is not the same as one that did not, and the table should say so.

    The finding is recorded the moment it is reported, and the step that reported it is
    still running — it is in the middle of the checks. What the row says about it is settled
    when it finishes, which is the next test.
    """
    progress = RunProgress()
    progress.apply("node_started", node_event("node_started", "emergency_response"))
    progress.apply(
        "validation_failed",
        node_event("validation_failed", "verify", message="cited 'x' which was not supplied"),
    )
    progress.apply("retry", node_event("retry", "emergency_response", attempt=2))

    assert progress.nodes["verify"].problems == ["cited 'x' which was not supplied"]
    assert progress.nodes["verify"].state == "running", "it is mid-check, not broken"
    assert progress.nodes["emergency_response"].state == "retrying"
    assert progress.nodes["emergency_response"].attempts == 2


def test_sections_are_collected_as_they_are_written() -> None:
    """The point of the stream: 16 sections appearing one at a time."""
    progress = RunProgress()
    for number in (1, 2, 3):
        progress.apply(
            "section_ready", node_event("section_ready", "identification_hazards", section=number)
        )
    assert progress.sections_ready == {1, 2, 3}
    assert progress.rows()[0]["sections"] == "1, 2, 3"


def test_run_finished_ends_the_run_and_keeps_its_payload() -> None:
    """The verdict comes from the event, not from anything the UI works out."""
    progress = RunProgress()
    progress.apply("node_started", node_event("node_started", "assemble"))
    progress.apply(
        "run_finished",
        {"type": "run_finished", "data": {"status": "approved", "passed": True, "sections": 16}},
    )
    assert progress.done is True
    assert progress.finished == {"status": "approved", "passed": True, "sections": 16}
    assert progress.nodes["assemble"].state == "done", "a node left running is finished by the end"


def test_the_document_event_is_kept_apart_from_the_progress() -> None:
    """It is the result, not a step."""
    progress = RunProgress()
    progress.apply(DOCUMENT_EVENT, {"run_id": "r1", "markdown": "# Sheet", "document": {}})
    assert progress.document is not None
    assert progress.nodes == {}


def test_an_error_event_is_recorded() -> None:
    """A crash must not look like a run that simply stopped."""
    progress = RunProgress()
    progress.apply("error", {"type": "error", "message": "ValueError: boom"})
    assert progress.error == "ValueError: boom"
    assert progress.done is True


# ------------------------------------------------------------------------------------------
# The banner
# ------------------------------------------------------------------------------------------


def test_an_approved_run_says_how_much_of_the_sheet_is_not_determined() -> None:
    """Passing every check is not the same claim as being a complete sheet.

    The count comes from the API's ``not_determined_count`` and the sentence around it from
    the renderer's own ``passed_banner``, so the screen cannot word it differently from the
    sheet beside it, and the UI counts nothing.
    """
    banner = banner_for(
        {"status": "approved", "passed": True},
        {"document": {"verification": {"reasons": [], "not_determined_count": 40}}},
    )
    assert banner.level == "success"
    assert banner.headline.startswith("VERIFICATION PASSED")
    assert "40 field(s) not determined" in banner.headline
    assert "**" not in banner.headline, "the Markdown emphasis is for the sheet, not the box"


def test_an_approved_run_with_no_count_still_says_it_passed() -> None:
    """Without the figure, the verdict is still the verdict — and claims nothing about it."""
    banner = banner_for({"status": "approved"}, {})
    assert banner.headline == "VERIFICATION PASSED"


def test_a_complete_sheet_gets_the_short_sentence() -> None:
    """Nothing undetermined, nothing to qualify."""
    banner = banner_for({"status": "approved"}, {"verification": {"not_determined_count": 0}})
    assert banner.headline == "VERIFICATION PASSED"


def test_a_needs_review_run_carries_l5s_own_reasons() -> None:
    """The UI repeats the verdict and the reasons; it does not decide either."""
    banner = banner_for(
        {
            "status": "needs_review",
            "passed": False,
            "unidentified_components": ["hydrogen chloride"],
        },
        {"document": {"verification": {"reasons": ["L5.components.all_identified: 1 of 2 …"]}}},
    )
    assert banner.level == "error"
    assert "NEEDS REVIEW" in banner.headline
    assert banner.reasons == ["L5.components.all_identified: 1 of 2 …"]
    assert banner.components and "hydrogen chloride" in banner.components[0]


def test_the_verification_report_is_found_inside_the_event_not_beside_it() -> None:
    """The ``run_document`` event nests the document, and reading it flat fails silently.

    Flat, the verification comes back empty: the banner stops saying how much is undetermined
    and the reasons expander disappears, with nothing to show that anything went wrong.
    """
    event = {
        "run_id": "r1",
        "markdown": "# Sheet",
        "document": {"verification": {"not_determined_count": 43, "reasons": ["because"]}},
    }
    assert verification_of(event)["not_determined_count"] == 43
    assert document_payload(event)["verification"]["reasons"] == ["because"]
    assert verification_of({"verification": {"not_determined_count": 43}}) == {}, (
        "a payload read at the wrong level yields nothing, rather than a wrong number"
    )

    banner = banner_for({"status": "approved"}, event)
    assert "43 field(s) not determined" in banner.headline


def test_a_run_with_no_verdict_is_not_reported_as_passing() -> None:
    """Silence is not approval."""
    assert banner_for(None, None).level == "warning"


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("unidentified_components", "not identified"),
        ("components_without_concentration", "no concentration"),
        ("components_without_hazard_data", "no classification"),
    ],
)
def test_each_component_warning_is_worded_for_the_reader(key: str, expected: str) -> None:
    """Three different problems with three different remedies."""
    lines = component_warnings({key: ["something"]})
    assert len(lines) == 1
    assert expected in lines[0]


# ------------------------------------------------------------------------------------------
# The Why? rows
# ------------------------------------------------------------------------------------------

DERIVATION = {
    "h_code": "H314",
    "hazard_class": "skin_corrosion_irritation",
    "category": "1B",
    "confidence": "high",
    "rule_id": "skin_corr.cat1_additivity",
    "computation": "sum(10%/5% + 1.5%/5%) = 2.300 >= 1",
    "citation": "UN GHS Rev.11 §3.2.3.3.4, Table 3.2.3",
    "margin_pct": 130.0,
    "margin_unit": "percent_of_threshold",
    "inputs": [
        {
            "component": "sodium hypochlorite",
            "category": "1B",
            "concentration_pct": 10.0,
            "value": 5.0,
            "note": "limit 5% generic",
        }
    ],
}


def test_a_margin_is_shown_with_the_unit_the_api_gave_it() -> None:
    """#41's whole point: the number alone means nothing, and the UI must not re-word it."""
    view = hazard_views([DERIVATION])[0]
    assert view.margin == "+130 % of threshold"
    assert view.title == "H314 — skin corrosion irritation, Category 1B"
    assert view.rule_id == "skin_corr.cat1_additivity"


def test_a_margin_that_does_not_apply_says_so() -> None:
    """Shown as such, rather than as a blank or a zero."""
    view = hazard_views([{**DERIVATION, "margin_pct": None, "margin_unit": "not_applicable"}])[0]
    assert view.margin == "not applicable to this rule"


def test_the_inputs_table_carries_every_component_the_rule_used() -> None:
    """The derivation's own inputs, which is what makes the result checkable."""
    rows = input_rows(hazard_views([DERIVATION])[0])
    assert rows == [
        {
            "component": "sodium hypochlorite",
            "category": "1B",
            "concentration (% w/w)": 10.0,
            "value": 5.0,
            "note": "limit 5% generic",
        }
    ]


def test_the_gap_checks_and_issue_tables_are_built_from_the_api_payload() -> None:
    """Three tabs, three reshapes, no judgement in any of them."""
    assert (
        gap_rows([{"field": "flash_point_c", "impact": "estimated", "raised_by": "rule_engine"}])[
            0
        ]["raised by"]
        == "rule_engine"
    )
    assert check_rows({"checks": [{"id": "L5.x", "passed": False, "detail": "d"}]})[0][""] == "❌"
    rows = issue_rows(
        {"issues_by_layer": {"L3": [{"rule_id": "L3.x", "severity": "warning", "message": "m"}]}}
    )
    assert rows[0]["layer"] == "L3"
    assert rows[0]["section"] == "—"


# ------------------------------------------------------------------------------------------
# What a step's row says, and what a failed run says
# ------------------------------------------------------------------------------------------
#
# Two words were wrong on the live demo and both are here. A verification step that raised a
# finding was drawn as "failed", which says the auditor broke when the auditor worked; and a
# run that produced nothing was drawn as "Run finished — unknown" over a row still reading
# "running", which says nothing a reader can act on.


def finish(status: str = "approved", **extra: Any) -> dict[str, Any]:
    """A ``run_finished`` event with the given verdict."""
    return {"type": "run_finished", "data": {"status": status, "passed": False, **extra}}


def test_a_verification_step_with_findings_is_blocked_and_not_failed() -> None:
    """The auditor found something, which is the auditor working.

    ``validation_failed`` is how a reporting layer announces what it found — L0 to L3 in
    ``verify``, the auditor at L4, the thirteen checks at L5. Reading it as "this step broke"
    sends a reader looking for a crash, and the count they actually want is right here.
    """
    progress = RunProgress()
    progress.apply("node_started", node_event("node_started", "auditor"))
    for message in ("Section 8 assigns hearing protection", "Section 1 has no supplier"):
        progress.apply(
            "validation_failed", node_event("validation_failed", "auditor", message=message)
        )
    progress.apply("node_finished", node_event("node_finished", "auditor"))

    row = progress.nodes["auditor"]
    assert row.state == "blocked"
    assert row.label == "blocked — 2 finding(s)"
    assert "failed" not in row.label
    assert progress.rows()[0]["state"] == "blocked — 2 finding(s)"


def test_a_verification_step_with_nothing_to_report_passed() -> None:
    """The other half of the pair. "done" would be true and would not be the news."""
    progress = RunProgress()
    progress.apply("node_started", node_event("node_started", "supervisor_final"))
    progress.apply("node_finished", node_event("node_finished", "supervisor_final"))

    assert progress.nodes["supervisor_final"].state == "passed"
    assert progress.nodes["supervisor_final"].label == "passed"


def test_an_ordinary_step_is_still_just_done() -> None:
    """``classify`` passes no judgement, so it has nothing to pass or be blocked by."""
    progress = RunProgress()
    progress.apply("node_started", node_event("node_started", "classify"))
    progress.apply("node_finished", node_event("node_finished", "classify"))

    assert progress.nodes["classify"].state == "done"


def test_needs_review_is_a_result_and_reads_as_one() -> None:
    """The verdict that must not be swept into the failure path.

    ``needs_review`` is the whole point of the verification stack: a sheet exists, it says
    why a human has to read it, and it is reported exactly as ``approved`` is.
    """
    progress = RunProgress()
    progress.apply("run_finished", finish("needs_review"))

    assert progress.status == "needs_review"
    assert progress.failed is False
    assert progress.reason == ""


def test_a_run_that_said_nothing_about_its_verdict_is_failed_and_not_unknown() -> None:
    """There are three outcomes and "unknown" is not one of them."""
    progress = RunProgress()

    assert progress.status == "failed"
    assert progress.failed is True


def test_a_failed_run_leaves_no_row_reading_running() -> None:
    """A row still saying "running" after the run is over is a display telling a lie."""
    progress = RunProgress()
    progress.apply("node_started", node_event("node_started", "emergency_response"))
    progress.apply("run_finished", finish("failed", reason="the run failed (RuntimeError)"))

    assert progress.nodes["emergency_response"].state == "failed"
    assert progress.status == "failed"
    assert progress.reason == "the run failed (RuntimeError)"


def test_an_error_event_settles_the_rows_too() -> None:
    """The stream can stop at an error without reaching a verdict; the rows still settle."""
    progress = RunProgress()
    progress.apply("node_started", node_event("node_started", "tox_eco_reg"))
    progress.apply("error", {"type": "error", "message": "RuntimeError: boom"})

    assert progress.nodes["tox_eco_reg"].state == "failed"


def test_the_demo_shows_one_calm_line_and_the_local_page_shows_the_reason() -> None:
    """The same failure, two readers, two different right answers.

    A visitor can do nothing with an exception type and should not be shown the deployment's
    internals; whoever is running this locally is the person who can fix the fault and is
    the last person who should be soothed. So the flag decides, and it comes from
    ``/health`` rather than from this process.
    """
    from sds_agent.ui.data import DEMO_FAILURE_NOTICE, failure_notice

    progress = RunProgress()
    progress.apply("error", {"type": "error", "message": "RuntimeError: the agent fell over"})
    progress.apply("run_finished", finish("failed", reason="the run failed (RuntimeError)"))

    assert failure_notice(progress, public_demo=True) == DEMO_FAILURE_NOTICE
    assert "try again shortly" in DEMO_FAILURE_NOTICE
    assert "RuntimeError" not in failure_notice(progress, public_demo=True)
    assert failure_notice(progress, public_demo=False) == "the run failed (RuntimeError)"


def test_a_run_that_produced_a_sheet_gets_no_failure_line_at_all() -> None:
    """Including one rescued by the templated re-run, which reported an error on the way.

    The first attempt's ``error`` event is still in the progress — it is true, and locally it
    is worth seeing — but the run finished and produced a sheet, so there is nothing to
    apologise for and no line to show.
    """
    from sds_agent.ui.data import failure_notice

    progress = RunProgress()
    progress.apply("error", {"type": "error", "message": "RuntimeError: the agent fell over"})
    progress.apply("run_finished", finish("approved"))

    assert failure_notice(progress, public_demo=True) == ""
    assert failure_notice(progress, public_demo=False) == ""
