"""What the page shows when a run produced no sheet, and what it must never show.

Driven through Streamlit's own ``AppTest`` over the real script, because the requirement is
about what reaches a screen: a visitor to the hosted demo must never meet a traceback, an
exception message, the word "unknown" or a row stuck on "running". Asserting that on the
functions alone would leave the page free to print the one thing it is asked not to.

The run is seeded into the session rather than performed. That is the state the page is in
after ``_stream_run`` returns, and it needs no server, no provider and no network — the same
trick the rerun test in ``test_app_smoke`` uses, for the same reason.
"""

from typing import Any

import pytest

pytest.importorskip("streamlit", reason="the UI is optional at test time")

from streamlit.testing.v1 import AppTest  # noqa: E402

from sds_agent.ui.client import API_ENV_VAR  # noqa: E402
from sds_agent.ui.data import (  # noqa: E402
    DEMO_FAILURE_NOTICE,
    NodeProgress,
    RunProgress,
)
from tests.unit.ui.test_public_demo import APP, health  # noqa: E402


def half_finished(status: str = "failed", **extra: Any) -> RunProgress:
    """A run that got as far as writing Sections 4–6 and then produced nothing.

    Two steps in two states, which is what makes the "no row left running" claim testable:
    ``verify`` had completed, ``emergency_response`` had not, and the second is the one that
    used to sit there reading "running" for as long as the page was open.
    """
    progress = RunProgress()
    progress.nodes["verify"] = NodeProgress(node="verify", state="running")
    progress.nodes["emergency_response"] = NodeProgress(
        node="emergency_response", state="running", message="writing 4 to 6"
    )
    progress.error = "SectionAgentFellOver: the emergency_response agent fell over"
    progress.apply(
        "run_finished",
        {
            "type": "run_finished",
            "data": {
                "status": status,
                "passed": False,
                "reason": "the run failed (SectionAgentFellOver) and the templated re-run "
                "failed too (SectionAgentFellOver)",
                **extra,
            },
        },
    )
    return progress


def page(monkeypatch: pytest.MonkeyPatch, body: dict[str, Any], progress: RunProgress) -> AppTest:
    """The real script, with ``/health`` answering as given and a run already in the session."""
    monkeypatch.setenv(API_ENV_VAR, "http://127.0.0.1:9")
    monkeypatch.setattr("sds_agent.ui.client.ApiClient.health", lambda self: body, raising=True)
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["progress"] = progress
    app.session_state["document"] = None
    app.run()
    assert not app.exception, app.exception
    return app


def everything(app: AppTest) -> str:
    """Every word the page put on the screen, in one string."""
    return " ".join(
        block.value for block in (*app.info, *app.warning, *app.error, *app.markdown, *app.caption)
    )


def test_the_demo_shows_one_calm_line_and_nothing_technical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole of what a visitor is told, and the whole of what they are not."""
    app = page(monkeypatch, health(public_demo=True), half_finished())
    text = everything(app)

    assert DEMO_FAILURE_NOTICE in text
    assert "SectionAgentFellOver" not in text, "no exception type reaches a visitor"
    assert "the emergency_response agent fell over" not in text, "nor an exception message"
    assert "Traceback" not in text
    assert "unknown" not in text.casefold()


def test_the_demo_resets_the_progress_rows_on_a_failed_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line saying "try again shortly" must not sit above eight rows of internals.

    The rows are a diagnosis, and on the demo there is nobody to diagnose anything: the
    visitor cannot act on which node stopped, and the row that stopped is the one thing on
    the page that would invite them to try.
    """
    app = page(monkeypatch, health(public_demo=True), half_finished())
    text = everything(app)

    assert 'class="sds-step-name"' not in text, "the rows are gone, not merely recoloured"
    assert "emergency_response" not in text
    assert DEMO_FAILURE_NOTICE in text


def test_a_local_page_shows_the_real_reason_and_keeps_the_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside demo mode nothing is softened, because the reader is the one who can fix it.

    A failure hidden behind a calm sentence on a developer's own machine is a failure that
    ships. So the reason is printed, the error the stream reported is printed, and the rows
    stay up with the step that died marked ``failed`` rather than ``running``.
    """
    app = page(monkeypatch, health(public_demo=False), half_finished())
    text = everything(app)

    assert DEMO_FAILURE_NOTICE not in text
    assert "SectionAgentFellOver" in text, "the real error, for the person who can act on it"
    assert 'class="sds-step-name"' in text, "the rows are the diagnosis and they stay"
    assert "emergency_response" in text


def test_no_row_is_left_reading_running_after_a_failed_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second half of the live-demo symptom, on the page itself."""
    app = page(monkeypatch, health(public_demo=False), half_finished())
    rows = " ".join(block.value for block in app.markdown if 'class="sds-step-name"' in block.value)

    assert "emergency_response" in rows, "the step is still listed"
    assert '"sds-step-state">running<' not in rows, "and not still said to be running"
    assert "failed" in rows


def test_a_needs_review_run_is_still_shown_as_a_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """The verdict that must not be caught by any of this.

    ``needs_review`` is a finished sheet that says why a human has to read it — the output
    the whole verification stack exists to produce. It gets the verdict banner, on the demo
    as everywhere else, and no failure line.
    """
    progress = half_finished(status="needs_review")
    app = page(monkeypatch, health(public_demo=True), progress)
    text = everything(app)

    assert DEMO_FAILURE_NOTICE not in text
    assert "needs review" in text, "the verdict is shown in L5's own words"


def test_the_page_says_when_the_prose_came_from_the_templated_re_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The third of the three places the fallback is declared.

    The manifest and the Markdown header are asserted in ``tests/unit/api``; this is the
    page. All three say one sentence, under one label, because a reader comparing them must
    not find three descriptions of one event — and because a sheet rescued this way is
    indistinguishable, on everything else, from a sheet off a server that never had a key.
    """
    from sds_agent.api.service import TEMPLATE_RERUN_NOTICE

    progress = RunProgress()
    progress.apply("run_finished", {"type": "run_finished", "data": {"status": "approved"}})
    app = page(monkeypatch, health(public_demo=True), progress)
    app.session_state["document"] = {
        "run_id": "r1",
        "name": "m4",
        "status": "approved",
        "markdown": "# Safety Data Sheet",
        "document": {"manifest": {"prose": TEMPLATE_RERUN_NOTICE}},
    }
    app.run()

    assert not app.exception, app.exception
    text = everything(app)
    assert f"Prose: {TEMPLATE_RERUN_NOTICE}" in text
    assert "the LLM was unavailable for this run" in text
