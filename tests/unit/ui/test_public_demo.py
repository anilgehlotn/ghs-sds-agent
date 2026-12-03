"""The notice the hosted demo shows, and the one it shows when there is no key at all.

The demo runs the real agents on a free tier with no Purple Book index, which is a weaker
thing than the system the README describes. A page that did not say so would be the one
dishonest surface in a project whose whole argument is that every claim is traceable — so
the notice is tested like any other claim, including the case where it must *not* appear.
"""

import pytest

pytest.importorskip("streamlit", reason="the UI is optional at test time")

from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

import sds_agent.ui.app  # noqa: E402
from sds_agent.ui.client import API_ENV_VAR  # noqa: E402
from sds_agent.ui.data import (  # noqa: E402
    PUBLIC_DEMO_NOTICE,
    TEMPLATE_ONLY_NOTICE,
    has_live_provider,
    provider_rows,
)

APP = str(Path(sds_agent.ui.app.__file__))


def health(**overrides: Any) -> dict[str, Any]:
    """A ``/health`` body, as the API sends one."""
    body: dict[str, Any] = {
        "status": "ok",
        "version": "0.1.0",
        "git_commit": "abc",
        "git_dirty": False,
        "mode": "gemini/gemini-3.5-flash-lite",
        "grounding": "none, index not built",
        "busy": False,
        "public_demo": True,
        "providers": [
            {"provider": "gemini", "slot": 1, "key_var": "GEMINI_API_KEY", "configured": True},
            {
                "provider": "gemini",
                "slot": 2,
                "key_var": "GEMINI_API_KEY_2",
                "configured": False,
            },
            {"provider": "template", "slot": 0, "key_var": "", "configured": True},
        ],
    }
    body.update(overrides)
    return body


def run_with(monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]) -> AppTest:
    """The real script, with ``/health`` answering as given and nothing else reachable."""
    monkeypatch.setenv(API_ENV_VAR, "http://127.0.0.1:9")
    monkeypatch.setattr("sds_agent.ui.client.ApiClient.health", lambda self: body, raising=True)
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    return app


def shown(app: AppTest) -> str:
    """Every info, warning and error box on the page, joined."""
    return " ".join(block.value for block in (*app.info, *app.warning, *app.error))


# ------------------------------------------------------------------------------------------
# The notice itself
# ------------------------------------------------------------------------------------------


def test_the_demo_notice_appears_when_the_server_says_it_is_a_public_demo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It says what is real, what is weaker here, and exactly how much weaker."""
    app = run_with(monkeypatch, health())
    text = shown(app)

    assert PUBLIC_DEMO_NOTICE in text
    assert "deterministic rule engine" in text
    assert "Purple Book index is not loaded here" in text
    assert "provision citations are not verified" in text
    assert "templated prose" in text


def test_the_notice_says_what_the_missing_index_actually_costs_and_no_more() -> None:
    """The narrow, true claim — and the plausible false one it must not make.

    Without a retriever L3 does not check provision citations: it records one
    ``L3.index.unavailable`` finding at severity ``warning``, and a warning moves no verdict.
    A live demo run measured against this code came back ``approved`` with no finding at any
    layer. So "the index is missing, therefore the sheet needs review" is a false explanation
    for a real outcome, and this page is the last place that should offer one.
    """
    assert "L3 reports that as a warning, not a failure" in PUBLIC_DEMO_NOTICE
    lowered = PUBLIC_DEMO_NOTICE.casefold()
    assert "needs_review" not in lowered
    assert "needs review" not in lowered


def test_the_notice_does_not_name_providers_the_deployment_may_not_have() -> None:
    """Which links exist is the deployment's business; the table below reads them live.

    The Space ships ``LLM_PROVIDER_CHAIN=gemini,template`` — Groq is not in it — so a notice
    promising "Gemini to Groq to template" would be wrong in the one place a reader looks to
    find out what is configured.
    """
    assert "Groq" not in PUBLIC_DEMO_NOTICE
    assert "Gemini" not in PUBLIC_DEMO_NOTICE
    assert "the chain configured here is listed below" in PUBLIC_DEMO_NOTICE


def test_there_is_no_notice_on_an_ordinary_local_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The notice is about the demo's limits; a local run does not have them."""
    app = run_with(monkeypatch, health(public_demo=False))

    assert PUBLIC_DEMO_NOTICE not in shown(app)


def test_the_notice_follows_the_server_and_not_this_processs_own_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The UI and the API are two processes and only one of them has the settings.

    Reading ``SDS_PUBLIC_DEMO`` here would let the notice be right about the wrong process —
    absent on a demo whose UI container was configured differently, or present on a laptop
    with a stray variable. ``/health`` is the only thing that knows.
    """
    monkeypatch.setenv("SDS_PUBLIC_DEMO", "1")
    app = run_with(monkeypatch, health(public_demo=False))

    assert PUBLIC_DEMO_NOTICE not in shown(app)


# ------------------------------------------------------------------------------------------
# What is configured
# ------------------------------------------------------------------------------------------


def test_the_provider_table_shows_names_and_a_yes_or_no_and_nothing_else() -> None:
    """A page the public can read must not be able to say anything about a key's value."""
    rows = provider_rows(health())

    assert rows == [
        {
            "provider": "gemini",
            "key": "key 1",
            "variable": "GEMINI_API_KEY",
            "configured": "yes",
        },
        {
            "provider": "gemini",
            "key": "key 2",
            "variable": "GEMINI_API_KEY_2",
            "configured": "no",
        },
        {
            "provider": "template",
            "key": "no key needed",
            "variable": "—",
            "configured": "yes",
        },
    ]


def test_the_template_link_does_not_count_as_a_configured_provider() -> None:
    """It needs no key, so counting it would turn "nothing is set" into "something is"."""
    assert has_live_provider(health()) is True
    assert (
        has_live_provider(
            health(
                providers=[{"provider": "template", "slot": 0, "key_var": "", "configured": True}]
            )
        )
        is False
    )
    assert has_live_provider({}) is False


def test_with_no_key_at_all_the_page_says_the_prose_is_templated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run still completes; what must not happen is it looking like a model wrote it."""
    app = run_with(
        monkeypatch,
        health(
            providers=[
                {
                    "provider": "gemini",
                    "slot": 1,
                    "key_var": "GEMINI_API_KEY",
                    "configured": False,
                },
                {"provider": "template", "slot": 0, "key_var": "", "configured": True},
            ]
        ),
    )
    text = shown(app)

    assert TEMPLATE_ONLY_NOTICE in text
    assert "not from a model" in text
    assert "classification is unaffected" in text


def test_a_server_with_a_key_does_not_claim_its_prose_is_templated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The negative of the above, so the warning cannot quietly become permanent."""
    app = run_with(monkeypatch, health())

    assert TEMPLATE_ONLY_NOTICE not in shown(app)


def test_an_unreachable_server_shows_neither_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no ``/health`` there is nothing to be honest *about*; the error says enough."""
    monkeypatch.setenv(API_ENV_VAR, "http://127.0.0.1:9")
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()

    assert not app.exception, app.exception
    text = shown(app)
    assert PUBLIC_DEMO_NOTICE not in text
    assert TEMPLATE_ONLY_NOTICE not in text
    assert "Cannot reach the API" in text
