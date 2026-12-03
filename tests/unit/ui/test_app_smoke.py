"""One smoke test over the real Streamlit script, through Streamlit's own AppTest.

What it is for: the app module is a script, so a typo in it is invisible to every other test
in this file's directory. AppTest runs it the way Streamlit does and fails on an exception.

It runs with no API behind it, which is the state a user will hit first — the UI and the
server are two processes and either can be started first. The app has to say so rather than
crash, and that is what is asserted.
"""

import pytest

pytest.importorskip("streamlit", reason="the UI is optional at test time")

from pathlib import Path  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

import sds_agent.ui.app  # noqa: E402
from sds_agent.ui.client import API_ENV_VAR  # noqa: E402

APP = str(Path(sds_agent.ui.app.__file__))
"""The installed module's own path: AppTest resolves a relative path against this file."""
UNUSED_PORT = "http://127.0.0.1:9"
"""A port nothing listens on, so the app meets a refused connection rather than a timeout."""


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """The real script, pointed at an API that is not there."""
    monkeypatch.setenv(API_ENV_VAR, UNUSED_PORT)
    return AppTest.from_file(APP, default_timeout=60)


def test_the_app_renders_with_no_api_and_says_what_to_start(app: AppTest) -> None:
    """A connection refused is a message, not a traceback."""
    app.run()

    assert not app.exception, app.exception
    assert app.title[0].value.endswith("Safety Data Sheet agent")
    errors = " ".join(block.value for block in app.error)
    assert "Cannot reach the API" in errors
    assert "sds-agent serve" in errors, "the message names the command that fixes it"


def test_the_generate_button_is_there_and_disabled_without_a_mixture(app: AppTest) -> None:
    """With no server there are no mixtures, so there is nothing to run."""
    app.run()

    buttons = {button.label: button for button in app.button}
    assert "Generate SDS" in buttons
    assert buttons["Generate SDS"].disabled is True


def test_the_page_says_it_only_displays(app: AppTest) -> None:
    """The hard rule of #15, on the page itself: the UI classifies nothing."""
    app.run()
    captions = " ".join(block.value for block in app.caption)
    assert "classifies nothing itself" in captions


def test_the_progress_rows_survive_the_rerun_that_follows_a_finished_run(
    app: AppTest,
) -> None:
    """The rows are drawn from the session, so the rerun at the end of a run keeps them.

    ``_stream_run`` calls ``st.rerun()`` once the document is in, so that the tiles above the
    Generate section — drawn before the first event arrived — are redrawn with the run's own
    figures. That rerun tears down the live ``st.status`` widget, and the question this
    answers is whether it takes the per-agent progress rows with it. It does not: they come
    from ``RunProgress`` in ``st.session_state``, which is exactly the state the page is in
    after the rerun, so seeding it here reproduces that moment with no server involved.
    """
    from sds_agent.ui.data import NodeProgress, RunProgress  # noqa: PLC0415

    progress = RunProgress()
    progress.nodes["classify"] = NodeProgress(node="classify", state="done", message="finished")
    progress.nodes["verify"] = NodeProgress(
        node="verify", state="retrying", message="L1 mismatch", attempts=2
    )
    progress.sections_ready = {1, 2, 3}
    progress.finished = {"status": "approved"}
    app.session_state["progress"] = progress
    app.session_state["document"] = None

    app.run()

    assert not app.exception, app.exception
    body = " ".join(block.value for block in app.markdown)
    assert "classify" in body and "verify" in body, "every step the stream reported is drawn"
    assert "L1 mismatch" in body, "the latest message rides along with the row"
    assert "attempt 2" in body
    assert "sds-step" in body, "drawn as the slim rows, not as a table"
    captions = " ".join(block.value for block in app.caption)
    assert "3 of 16 sections written" in captions
