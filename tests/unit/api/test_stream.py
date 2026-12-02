"""The SSE stream: the events, the keep-alive, the document, and what a dropped client leaves.

The stream is the only part of the API with state that can be left behind — a run gate, a
provider concurrency slot, a half-written run — so most of these tests are about what happens
when a run does not end the way it meant to.
"""

import asyncio
import json
import threading
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from sds_agent.api import KEEPALIVE_LINE, event_line, with_keepalive
from sds_agent.api.app import DOCUMENT_EVENT
from sds_agent.graph import NODE_ORDER
from tests.unit.api.conftest import M4, mixture_payload


def parse_sse(text: str) -> list[tuple[str, Any]]:
    """The (event name, payload) pairs in one SSE body, comments left out."""
    messages: list[tuple[str, Any]] = []
    for block in text.split("\n\n"):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines or lines[0].startswith(":"):
            continue
        name = next((line[len("event: ") :] for line in lines if line.startswith("event: ")), "")
        data = next((line[len("data: ") :] for line in lines if line.startswith("data: ")), "{}")
        messages.append((name, json.loads(data)))
    return messages


def stream_m4(client: TestClient, name: str = M4) -> list[tuple[str, Any]]:
    """Run m4 through the stream and collect every message."""
    with client.stream(
        "POST", "/sds/stream", params={"name": name}, json=mixture_payload(name)
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())
    return parse_sse(body)


def test_the_stream_reports_the_run_in_order(client: TestClient) -> None:
    """A progress display is only as good as the order of what it is told."""
    messages = stream_m4(client)
    names = [name for name, _ in messages]

    assert names[0] == "run_started"
    assert names[-1] == DOCUMENT_EVENT
    assert names[-2] == "run_finished"
    assert names.count("run_started") == 1
    assert names.count("run_finished") == 1

    started = [payload["node"] for name, payload in messages if name == "node_started"]
    assert set(started) == set(NODE_ORDER)
    # Each node's start precedes its own finish, which is what a progress bar reads.
    for node in NODE_ORDER:
        first_start = next(
            index
            for index, (name, payload) in enumerate(messages)
            if name == "node_started" and payload["node"] == node
        )
        first_finish = next(
            index
            for index, (name, payload) in enumerate(messages)
            if name == "node_finished" and payload["node"] == node
        )
        assert first_start < first_finish, node


def test_every_message_names_its_type_and_carries_the_whole_event(client: TestClient) -> None:
    """``event:`` is how a browser subscribes per type instead of parsing everything."""
    messages = stream_m4(client)

    for name, payload in messages:
        if name == DOCUMENT_EVENT:
            continue
        assert payload["type"] == name, "the SSE name is the event's own type"
        assert payload["timestamp"], "every event is timestamped"


def test_run_finished_carries_the_l5_status(client: TestClient) -> None:
    """``passed`` could not tell ``approved`` from ``needs_review``; now the event says."""
    finished = dict(stream_m4(client))["run_finished"]["data"]

    assert finished["status"] == "approved"
    assert finished["passed"] is True
    assert finished["sections"] == 16
    assert finished["unidentified_components"] == []
    assert finished["components_without_concentration"] == []
    assert finished["components_without_hazard_data"] == []


def test_run_finished_names_a_component_that_counted_for_nothing(client: TestClient) -> None:
    """A client watching only the stream must still learn the hazards are incomplete."""
    payload = {
        "components": [
            {"iupac_name": "hydrogen chloride", "concentration_pct": 11.5},
            {"iupac_name": "oxidane", "concentration_pct": 88.5},
        ]
    }
    with client.stream("POST", "/sds/stream", json=payload) as response:
        messages = parse_sse("".join(response.iter_text()))

    finished = dict(messages)["run_finished"]["data"]
    assert finished["status"] == "needs_review"
    assert finished["unidentified_components"] == ["hydrogen chloride"]


def test_the_last_message_carries_the_document_and_the_sheet(client: TestClient) -> None:
    """So a client that watched the run does not have to ask for the result."""
    name, payload = stream_m4(client)[-1]

    assert name == DOCUMENT_EVENT
    assert payload["status"] == "approved"
    assert payload["document"]["schema"] == "sds-agent/sds-document/v1"
    codes = sorted(
        {
            h["h_code"]
            for h in payload["document"]["document"]["section_2"]["classification"]["hazards"]
        }
    )
    assert codes == ["H314", "H318", "H400", "H411"]
    for number in range(1, 17):
        assert f"## Section {number} — " in payload["markdown"]

    # And the run id in it is enough to fetch the same thing again later.
    stored = client.get(f"/runs/{payload['run_id']}")
    assert stored.status_code == 200
    assert stored.json()["document"] == payload["document"]


def test_a_streamed_run_is_stored_like_a_posted_one(client: TestClient) -> None:
    """A dropped connection should not be the difference between having a sheet and not."""
    payload = dict(stream_m4(client))[DOCUMENT_EVENT]
    assert client.get(f"/runs/{payload['run_id']}").json()["markdown"] == payload["markdown"]


# ------------------------------------------------------------------------------------------
# The keep-alive
# ------------------------------------------------------------------------------------------


def test_an_event_is_one_sse_message() -> None:
    """A newline inside ``data:`` would split one message into two, so the JSON is one line."""
    line = event_line("node_started", {"type": "node_started", "message": "writing\nsections"})

    assert line.startswith("event: node_started\ndata: {")
    assert line.endswith("\n\n")
    assert line.count("\n") == 3, "name, data, and the blank line that ends the message"
    assert json.loads(line.splitlines()[1][len("data: ") :])["message"] == "writing\nsections"


@pytest.mark.asyncio
async def test_a_quiet_stream_is_kept_alive() -> None:
    """A full run is mostly silent while three agents write; an idle socket gets closed.

    The comment is the protocol's own no-op: the browser discards it and the connection stays
    open. The interval here is milliseconds so the test does not wait for the real one.
    """

    async def slow() -> Any:
        """Two events with a long gap between them."""
        yield "first"
        await asyncio.sleep(0.12)
        yield "second"

    seen = [item async for item in with_keepalive(slow(), interval=0.02)]

    assert seen[0] == "first"
    assert seen[-1] == "second"
    assert None in seen, "the quiet stretch produced at least one keep-alive"
    assert KEEPALIVE_LINE.startswith(":"), "an SSE comment, which the client ignores"


@pytest.mark.asyncio
async def test_the_keepalive_does_not_cancel_the_run_it_is_waiting_on() -> None:
    """``wait_for`` around the run's own generator would cancel the run on the first silence.

    Which is why the source is drained by a task into a queue. If this regressed, a run longer
    than the keep-alive interval — every real run — would die of its own keep-alive.
    """
    finished = False

    async def slow() -> Any:
        """One event, a long pause, then a second that only arrives if nothing cancelled us."""
        nonlocal finished
        yield "first"
        await asyncio.sleep(0.1)
        yield "second"
        finished = True

    seen = [item async for item in with_keepalive(slow(), interval=0.01)]

    assert finished is True
    assert [item for item in seen if item is not None] == ["first", "second"]


@pytest.mark.asyncio
async def test_an_error_in_the_run_reaches_the_client() -> None:
    """A crash must not look like a run that simply stopped."""

    async def broken() -> Any:
        """Fails after its first event, the way an exploding node does."""
        yield "first"
        raise RuntimeError("node exploded")

    with pytest.raises(RuntimeError, match="node exploded"):
        _ = [item async for item in with_keepalive(broken(), interval=0.01)]


@pytest.mark.asyncio
async def test_a_consumer_that_walks_away_closes_what_it_was_reading() -> None:
    """Closing the keep-alive closes the queue it was draining, and nothing further.

    What it drains is a queue the run fills, not the run — ``api.app._stream``. The run is a
    task holding the run gate, and it has to be, because its nodes are on worker threads that
    cannot be interrupted: see ``test_disconnect.py`` for what releasing the gate as though
    they could cost.
    """
    closed = False

    async def source() -> Any:
        """A drainer that notices being closed."""
        nonlocal closed
        try:
            yield "first"
            await asyncio.sleep(0.5)
            yield "second"
        finally:
            closed = True

    stream = with_keepalive(source(), interval=0.01)
    assert await anext(stream) == "first"
    await stream.aclose()

    assert closed is True, "the drainer was closed with its consumer"


# ------------------------------------------------------------------------------------------
# One run at a time, and what a dropped client leaves behind
# ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_runs_at_once_are_serialised_and_both_succeed(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``LLM_MAX_CONCURRENCY`` is per client and a provider's rate limit is per key.

    Two runs at once would each build their own clients and permit twice the calls in flight,
    so whole runs are serialised. A second request waits rather than being refused: a caller
    sees a slow response, which needs no explaining, instead of an error that does.
    """
    from sds_agent.api import app as app_module

    real = app_module.final_state
    lock = threading.Lock()
    live = 0
    most = 0

    def counting(*args: Any, **kwargs: Any) -> Any:
        """Record how many runs are inside the graph at once."""
        nonlocal live, most
        with lock:
            live += 1
            most = max(most, live)
        try:
            time.sleep(0.05)
            return real(*args, **kwargs)
        finally:
            with lock:
                live -= 1

    monkeypatch.setattr(app_module, "final_state", counting)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first, second = await asyncio.gather(
            client.post("/sds", params={"name": M4}, json=mixture_payload(M4)),
            client.post("/sds", params={"name": M4}, json=mixture_payload(M4)),
        )

    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["status"] == "approved" and second.json()["status"] == "approved"
    assert first.json()["run_id"] != second.json()["run_id"], "two runs, not one answer twice"
    assert most == 1, f"{most} runs were inside the graph at once"


def test_classify_does_not_wait_for_a_run(client: TestClient) -> None:
    """The slider endpoint takes no gate, so it answers while a run holds one."""
    app = client.app  # type: ignore[attr-defined]

    async def classify_while_a_run_holds_the_gate() -> Any:
        """Classify while the gate belongs to a run, as a slider would during one."""
        held = asyncio.Event()

        async def work() -> None:
            """Stand in for a run: hold the gate until the classification is done."""
            await held.wait()

        task = await app.state.gate.start(work)
        assert app.state.gate.busy is True
        try:
            return client.post("/classify", json=mixture_payload(M4))
        finally:
            held.set()
            await task

    response = asyncio.run(classify_while_a_run_holds_the_gate())
    assert response.status_code == 200
    assert response.json()["classification"]["hazards"]


def _free_within(client: TestClient, *, seconds: float) -> bool:
    """Whether the run gate is free, waiting for the abandoned run to finish.

    Deliberately not immediate: the client leaving does not end the run, so the gate stays
    shut until the work really stops. In template mode that is a fraction of a second.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if client.get("/health").json()["busy"] is False:
            return True
        time.sleep(0.05)
    return False


def test_a_dropped_client_leaves_the_server_usable(client: TestClient) -> None:
    """A client can go away and the next request still works.

    The run it abandoned carries on to the end and keeps the gate until it does — which is
    the only honest option, since its nodes are on worker threads nothing can interrupt, and
    freeing the gate early let the next run double the provider concurrency limit.
    ``test_disconnect.py`` measures that with a slow model; this only holds that a dropped
    connection leaves nothing wedged.
    """
    with client.stream("POST", "/sds/stream", json=mixture_payload(M4)) as response:
        assert response.status_code == 200
        for _ in response.iter_lines():
            break  # walk away mid-run, as a closed browser tab does

    assert _free_within(client, seconds=20.0), "the gate was never released"

    # And the server is still usable: a full run straight afterwards succeeds.
    again = client.post("/sds", params={"name": M4}, json=mixture_payload(M4))
    assert again.status_code == 200
    assert again.json()["status"] == "approved"
