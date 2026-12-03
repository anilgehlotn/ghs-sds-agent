"""What the API does when a run goes wrong in the LLM path.

The live demo must always show a sheet, and must never show an error. Those are two claims
and this file is both of them:

* a failure anywhere in the LLM path is answered with one re-run of the same mixture in
  template mode, which needs no key and makes no call — and the sheet that comes back says
  so, in the manifest and on the sheet itself;
* a failure of *that* is a clean failure — ``status: failed`` with a short reason, the gate
  released, no document saved, and nothing anywhere reading ``unknown``.

**The seam.** The thing under test is the API's decision, which is taken around
``final_state`` and ``stream_sds``, so that is where the failure is injected: the stand-in
raises on the attempt that carries no settings and delegates on the one that carries template
settings. Those two calls are exactly what distinguishes the first attempt from the re-run in
production, so a test driving them drives the real branch. Nothing here needs a provider, a
key or a network.
"""

from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sds_agent.api import app as api_app
from sds_agent.api.service import TEMPLATE_RERUN_NOTICE
from sds_agent.graph import StreamEvent
from tests.unit.api.conftest import M4, mixture_payload
from tests.unit.api.test_stream import parse_sse


class SectionAgentFellOver(RuntimeError):
    """Stands in for anything raising inside the LLM path.

    Deliberately not an ``LLMError``. The re-run is not reserved for provider trouble: a
    ``TypeError`` in prompt building, a provider refusing the whole request, an auditor
    crashing on a reply it could not read — the demo owes a visitor a sheet whichever it was,
    and the reason is a matter for the log.
    """


@pytest.fixture
def llm_path_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the first attempt raise, and let the templated re-run run for real."""
    real = api_app.final_state

    def crashing(mixture: Any, **kwargs: Any) -> Any:
        if kwargs.get("settings") is None:
            raise SectionAgentFellOver("the emergency_response agent fell over")
        return real(mixture, **kwargs)

    monkeypatch.setattr(api_app, "final_state", crashing, raising=True)


@pytest.fixture
def every_attempt_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make both attempts raise, which is the only way a run ends with no sheet."""

    def crashing(mixture: Any, **kwargs: Any) -> Any:
        raise SectionAgentFellOver("the emergency_response agent fell over")

    monkeypatch.setattr(api_app, "final_state", crashing, raising=True)


@pytest.fixture
def stream_llm_path_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same, for the streamed run: one node starts, then the attempt raises.

    A node is started first on purpose. That is what left a row reading "running" on the
    live demo with nothing to settle it, so the test has to reproduce a run that got
    somewhere before it died.
    """
    real = api_app.stream_sds

    def crashing(mixture: Any, **kwargs: Any) -> AsyncIterator[StreamEvent]:
        if kwargs.get("settings") is not None:
            return real(mixture, **kwargs)

        async def one_step_then_nothing() -> AsyncIterator[StreamEvent]:
            yield StreamEvent(
                type="node_started", node="emergency_response", message="writing 4 to 6"
            )
            raise SectionAgentFellOver("the emergency_response agent fell over")

        return one_step_then_nothing()

    monkeypatch.setattr(api_app, "stream_sds", crashing, raising=True)


@pytest.fixture
def stream_every_attempt_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both streamed attempts raise."""

    def crashing(mixture: Any, **kwargs: Any) -> AsyncIterator[StreamEvent]:
        async def one_step_then_nothing() -> AsyncIterator[StreamEvent]:
            yield StreamEvent(
                type="node_started", node="emergency_response", message="writing 4 to 6"
            )
            raise SectionAgentFellOver("the emergency_response agent fell over")

        return one_step_then_nothing()

    monkeypatch.setattr(api_app, "stream_sds", crashing, raising=True)


# ------------------------------------------------------------------------------------------
# The automatic templated re-run
# ------------------------------------------------------------------------------------------


def test_a_crash_in_the_llm_path_comes_back_as_a_templated_sheet(
    client: TestClient, llm_path_fails: None
) -> None:
    """The first claim: a visitor gets a sheet.

    A whole sheet, not a degraded one. The classification is deterministic, so every hazard,
    every H-code and every number is what the first attempt would have produced; the prose
    is the rule engine's own statements instead of a model's.
    """
    response = client.post("/sds", params={"name": M4}, json=mixture_payload(M4))

    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"approved", "needs_review"}
    assert body["document"]["document"]["section_2"]["classification"]["hazards"]
    assert "SectionAgentFellOver" not in response.text, "no exception reaches the caller"


def test_the_templated_sheet_says_it_is_templated_in_all_three_places(
    client: TestClient, llm_path_fails: None
) -> None:
    """The second claim, which is the one that keeps the first one honest.

    A sheet rescued this way looks exactly like a sheet from a server that was never given a
    key — the models map reads ``template`` either way — so the manifest alone could not tell
    them apart, and the difference matters to a reader deciding what the prose is worth. The
    manifest, the Markdown header and the UI therefore all carry the same sentence, and this
    asserts the first two; ``tests/unit/ui`` asserts the third.
    """
    body = client.post("/sds", params={"name": M4}, json=mixture_payload(M4)).json()

    assert body["manifest"]["prose"] == TEMPLATE_RERUN_NOTICE
    assert f"- **Prose:** {TEMPLATE_RERUN_NOTICE}" in body["markdown"]
    assert "the LLM was unavailable for this run" in body["markdown"]


def test_an_ordinary_run_says_nothing_about_a_fallback_that_did_not_happen(
    client: TestClient,
) -> None:
    """The negative. A manifest key that appeared on every run would mean nothing."""
    body = client.post("/sds", params={"name": M4}, json=mixture_payload(M4)).json()

    assert "prose" not in body["manifest"]
    assert "- **Prose written by:**" in body["markdown"]
    assert "the LLM was unavailable" not in body["markdown"]


def test_the_streamed_run_is_rescued_too_and_ends_with_one_verdict(
    client: TestClient, stream_llm_path_fails: None
) -> None:
    """The path the UI actually uses.

    The re-run streams its own events over the top of the failed attempt's, so the display
    ends up describing the run that produced the sheet — and there is exactly one
    ``run_finished``, because the failed attempt never reached one.
    """
    with client.stream(
        "POST", "/sds/stream", params={"name": M4}, json=mixture_payload(M4)
    ) as response:
        messages = parse_sse("".join(response.iter_text()))

    names = [name for name, _ in messages]
    assert names.count("run_finished") == 1
    finished = next(payload for name, payload in messages if name == "run_finished")
    assert finished["data"]["status"] in {"approved", "needs_review"}
    document = next(payload for name, payload in messages if name == api_app.DOCUMENT_EVENT)
    assert document["document"]["manifest"]["prose"] == TEMPLATE_RERUN_NOTICE


# ------------------------------------------------------------------------------------------
# When even the re-run fails
# ------------------------------------------------------------------------------------------


def test_a_run_that_produces_nothing_ends_as_failed_with_a_reason(
    client: TestClient, stream_every_attempt_fails: None
) -> None:
    """Never ``unknown``, and never silence.

    The symptom this replaces: the stream stopped after the error event, the UI had no
    verdict to show, and it printed its own default — "Run finished — unknown" — beside a row
    still reading "running". Both halves are fixed here. The stream ends with a verdict a
    reader can act on, and it is one of the three that exist.
    """
    with client.stream(
        "POST", "/sds/stream", params={"name": M4}, json=mixture_payload(M4)
    ) as response:
        messages = parse_sse("".join(response.iter_text()))

    names = [name for name, _ in messages]
    assert names[-1] == "run_finished", "the last word is a verdict, not a dropped connection"
    assert api_app.DOCUMENT_EVENT not in names, "there is no document to send"
    finished = next(payload for name, payload in messages if name == "run_finished")
    assert finished["data"]["status"] == "failed"
    assert finished["data"]["reason"], "a verdict with no reason is the old 'unknown' again"
    assert finished["data"]["run_id"]


def test_the_reason_a_run_failed_names_types_and_quotes_nothing(
    client: TestClient, stream_every_attempt_fails: None
) -> None:
    """The reason crosses to a public page, so it is built from class names alone.

    An exception *message* can carry a prompt, a request body, a URL with a key in its query
    string or a provider's own text. A class name can carry none of those and still tells an
    operator reading the log which fault this was.
    """
    with client.stream(
        "POST", "/sds/stream", params={"name": M4}, json=mixture_payload(M4)
    ) as response:
        body = "".join(response.iter_text())

    finished = next(payload for name, payload in parse_sse(body) if name == "run_finished")
    reason = finished["data"]["reason"]
    assert "SectionAgentFellOver" in reason, "the type is named, which is what identifies it"
    assert "the emergency_response agent fell over" not in reason, "the message is not quoted"
    assert "Traceback" not in body


def test_a_failed_run_saves_no_document_and_still_answers_for_itself(
    client: TestClient, stream_every_attempt_fails: None
) -> None:
    """Nothing that could be read as a safety data sheet is written. The run is still known.

    Those two pull in opposite directions and both are requirements. A client that watched a
    run happen must not be told there was no such run — so a failure record is kept under the
    run id — and nothing on disk may look like a finished sheet, so the record is not a
    document with a flag in it.
    """
    with client.stream(
        "POST", "/sds/stream", params={"name": M4}, json=mixture_payload(M4)
    ) as response:
        messages = parse_sse("".join(response.iter_text()))

    run_id = next(payload for name, payload in messages if name == "run_finished")["data"]["run_id"]
    stored = client.get(f"/runs/{run_id}")

    assert stored.status_code == 200
    assert stored.json()["status"] == "failed"
    assert stored.json()["reason"], "it says what became of the run"
    assert stored.json()["document"] == {}
    assert stored.json()["markdown"] == ""


def test_a_failed_run_releases_the_gate(
    client: TestClient, stream_every_attempt_fails: None
) -> None:
    """One run at a time must not become no runs ever.

    The gate is released by the task that owns the work, so a failure cannot hold it — but
    "cannot" is the kind of claim that stops being true after a refactor, and a server stuck
    at ``busy`` forever is the worst outcome in this file.
    """
    with client.stream(
        "POST", "/sds/stream", params={"name": M4}, json=mixture_payload(M4)
    ) as response:
        "".join(response.iter_text())

    assert client.get("/health").json()["busy"] is False
    assert client.post("/sds", params={"name": M4}, json=mixture_payload(M4)).status_code in {
        200,
        503,
    }, "a second run is accepted, whatever it then does"


def test_the_plain_endpoint_fails_cleanly_rather_than_returning_half_a_sheet(
    client: TestClient, every_attempt_fails: None
) -> None:
    """``/sds`` has no stream to carry a verdict, so it answers 503 and names the run.

    503 and not 500: nothing is wrong with the request, the same one may well work later,
    and the body carries the run id so the failure can be asked about through
    ``/runs/{id}`` exactly as a streamed one can.
    """
    response = client.post("/sds", params={"name": M4}, json=mixture_payload(M4))

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["status"] == "failed"
    assert detail["reason"]
    assert client.get(f"/runs/{detail['run_id']}").json()["status"] == "failed"
    assert "Traceback" not in response.text
