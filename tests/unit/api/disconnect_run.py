"""Disconnect an SSE run mid-flight, then start another, and report what overlapped.

Run as a subprocess by ``test_disconnect.py``, for the reason ``tests/unit/llm/slow_run.py``
gives: a graph run cannot be abandoned in-process. Its nodes are on LangGraph's worker
threads and ``ThreadPoolExecutor`` joins its workers at interpreter exit, so a test that
merely stopped waiting would hang the whole suite at the end rather than fail.

Two things here are deliberate and neither is incidental to the measurement:

* **A real server on a real socket.** httpx's ASGI transport buffers the whole response before
  the first line reaches the caller, so "disconnecting" over it happens after the run has
  already finished and measures nothing. Measured that way, the bug this file exists for was
  invisible.
* **A chat model that sleeps.** The question is whether provider calls from an abandoned run
  overlap the next run's, and calls that take microseconds cannot be shown to overlap or not.

::

    python -m tests.unit.api.disconnect_run <tmp_dir> <port>

prints one JSON object: when the client went away, when the run gate was released, every call
with its start and end, the greatest number in flight across both runs, and whether the
abandoned run still stored its document.
"""

import asyncio
import json
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml

from sds_agent.agents.auditor import Auditor
from sds_agent.agents.base import default_agents
from sds_agent.agents.grounding import Grounding
from sds_agent.agents.outputs import ProseField
from sds_agent.api import GroundingProvider, create_app
from sds_agent.config import Settings
from sds_agent.llm.client import LLMClient
from sds_agent.models import Component, MixtureInput

MIXTURE = Path("eval/mixtures/m1_ethanol_70.yaml")

CALL_SECONDS = 0.5
"""How long one fake provider call takes.

Long enough that an overlap is unambiguous — the gate was released 58 ms after the disconnect
before this was fixed, so a call measured in microseconds could not have shown it — and short
enough that the whole subprocess runs in a few seconds.
"""

CONCURRENCY_LIMIT = 2
"""``LLM_MAX_CONCURRENCY`` for the run's client. The number the measurement is judged against:
two runs overlapping would put up to four calls in flight through two clients of two each."""

NO_DATA = "No data available."
"""What the fake answers with: a stated absence, which needs no citation to be accepted.

It does leave fields blank that L2 requires for a flammable mixture, so two agents exhaust
their retries and one run makes seven calls over several supersteps instead of three in one.
That is what this file wants — work still to come after the client has gone.
"""

T0 = time.monotonic()


def now() -> float:
    """Seconds since the subprocess started, rounded for a readable report."""
    return round(time.monotonic() - T0, 3)


@dataclass
class Recorder:
    """Every provider call, with when it started and ended, labelled by its client.

    Labelled per client, not by a mutable "current run": a call that the abandoned run's
    threads start *after* the next run has begun has to be attributed to the abandoned run,
    which is the entire question being asked.
    """

    events: list[dict[str, Any]] = field(default_factory=list)
    in_flight: int = 0
    max_in_flight: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def start(self, tag: str) -> int:
        """Record one call starting, returning its index."""
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.events.append({"tag": tag, "started": now(), "ended": None})
            return len(self.events) - 1

    def end(self, index: int) -> None:
        """Record one call finishing."""
        with self._lock:
            self.in_flight -= 1
            self.events[index]["ended"] = now()

    def of(self, tag: str) -> list[dict[str, Any]]:
        """Every call one client made."""
        return [event for event in self.events if event["tag"] == tag]


@dataclass
class SlowChat:
    """A chat model that sleeps, and says which run's client it belongs to."""

    rec: Recorder
    tag: str
    delay: float = CALL_SECONDS

    def with_structured_output(self, schema: type) -> "SlowStructured":
        """Bind an output schema, as the LangChain integrations do."""
        return SlowStructured(parent=self, schema=schema)


@dataclass
class SlowStructured:
    """The structured-output view of a :class:`SlowChat`."""

    parent: SlowChat
    schema: type

    async def ainvoke(self, messages: Any) -> Any:
        """Sleep, then answer with a stated absence in the shape the agent asked for."""
        index = self.parent.rec.start(self.parent.tag)
        try:
            await asyncio.sleep(self.parent.delay)
        finally:
            self.parent.rec.end(index)
        values: dict[str, Any] = {}
        for name, info in self.schema.model_fields.items():
            annotation = str(info.annotation)
            values[name] = [] if "list" in annotation else ProseField(text=NO_DATA, citation_ids=[])
        return self.schema(**values)


def slow_agents(rec: Recorder, cache_dir: Path, tag: str) -> list[Any]:
    """The four agents, the three prose ones sharing one slow client.

    ``LLM_MODE=live`` so the cache cannot answer instead of the model, and a cache directory
    per run so one run's answers cannot serve the other and skip the calls being measured.
    """
    client = LLMClient(
        settings=Settings(
            LLM_PROVIDER="fake",
            LLM_MODEL="slow-fake-1",
            LLM_MODE="live",
            LLM_MAX_CONCURRENCY=CONCURRENCY_LIMIT,
        ),
        cache_dir=cache_dir,
        chat_model=SlowChat(rec=rec, tag=tag),
    )
    return list(default_agents(client=client, grounding=Grounding()))


def mixture_body() -> dict[str, Any]:
    """One evaluation mixture as a request body."""
    payload = yaml.safe_load(MIXTURE.read_text(encoding="utf-8"))
    MixtureInput(components=[Component(**c) for c in payload["components"]])
    return {"components": payload["components"]}


def build_app(tmp: Path, rec: Recorder, label: dict[str, str]) -> Any:
    """The real application, with the slow client injected into whichever run starts next.

    The API builds its own agents from the settings, as it should; a fake provider would give
    them no client at all. So the two entry points are wrapped rather than the app being made
    to accept agents, which would be a production seam existing only for this measurement.
    """
    from sds_agent.api import app as app_module

    app = create_app(
        settings=Settings(LLM_PROVIDER="fake", LLM_MODEL="slow-fake-1"),
        runs_dir=tmp / "runs",
    )
    nothing = Grounding(retriever=None, unavailable_reason="not used in this measurement")
    app.state.grounding = GroundingProvider(
        loader=lambda: nothing, reloader=lambda: nothing, retry_seconds=3600.0
    )

    real_stream, real_final = app_module.stream_sds, app_module.final_state

    def patched_stream(mixture: Any, **kwargs: Any) -> Any:
        """``stream_sds`` with this run's slow agents."""
        tag = label["next"]
        kwargs.update(agents=slow_agents(rec, tmp / tag, tag), reviewer=Auditor(client=None))
        return real_stream(mixture, **kwargs)

    def patched_final(mixture: Any, **kwargs: Any) -> Any:
        """``final_state`` with this run's slow agents."""
        tag = label["next"]
        kwargs.update(agents=slow_agents(rec, tmp / tag, tag), reviewer=Auditor(client=None))
        return real_final(mixture, **kwargs)

    app_module.stream_sds = patched_stream
    app_module.final_state = patched_final
    return app


def free_port() -> int:
    """A port nothing is listening on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


async def measure(tmp: Path, port: int) -> dict[str, Any]:
    """Disconnect one run mid-flight, start another, and report the timings."""
    rec = Recorder()
    label = {"next": "run1"}
    app = build_app(tmp, rec, label)

    server = uvicorn.Server(
        uvicorn.Config(app=app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        await asyncio.sleep(0.02)

    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
            await _disconnect_mid_run(client)
            disconnected_at = now()

            released_at = await _wait_for_free_gate(client)

            label["next"] = "run2"
            second = await client.post("/sds", json=mixture_body())

            return _report(rec, disconnected_at, released_at, second, tmp / "runs")
    finally:
        server.should_exit = True
        thread.join(timeout=10)


async def _disconnect_mid_run(client: httpx.AsyncClient) -> None:
    """Start a streamed run, stop reading as soon as a prose agent has begun, and hang up.

    The run id is never learned, on purpose: it arrives in the document event, which is the
    last thing a run sends, and the point of this is to leave long before that. Whether the
    abandoned run finished is read off the stored runs instead.
    """
    async with client.stream("POST", "/sds/stream", json=mixture_body()) as response:
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = json.loads(line[len("data: ") :])
            if payload.get("type") == "node_started" and payload.get("node") in {
                "emergency_response",
                "handling_exposure",
                "tox_eco_reg",
            }:
                return


async def _wait_for_free_gate(client: httpx.AsyncClient, timeout: float = 30.0) -> float | None:
    """When ``/health`` first reports the server free again."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (await client.get("/health")).json()["busy"] is False:
            return now()
        await asyncio.sleep(0.02)
    return None


def _report(
    rec: Recorder,
    disconnected_at: float,
    released_at: float | None,
    second: httpx.Response,
    runs_dir: Path,
) -> dict[str, Any]:
    """Everything the parent process asserts on."""
    run1, run2 = rec.of("run1"), rec.of("run2")
    ended = [event["ended"] for event in run1 if event["ended"] is not None]
    return {
        "disconnected_at": disconnected_at,
        "gate_released_at": released_at,
        "calls_run1": len(run1),
        "calls_run2": len(run2),
        "run1_calls_started_after_disconnect": sum(
            1 for event in run1 if event["started"] > disconnected_at
        ),
        "run1_last_call_ended": max(ended) if ended else None,
        "run2_first_call_started": min((e["started"] for e in run2), default=None),
        "max_in_flight": rec.max_in_flight,
        "concurrency_limit": CONCURRENCY_LIMIT,
        "second_run_status": second.status_code,
        "second_run_verdict": second.json().get("status") if second.status_code == 200 else None,
        # Two stored documents means the abandoned run finished and wrote its own: the work
        # was not thrown away, it just has no client.
        "stored_documents": len(list(runs_dir.glob("*/document.json"))) if runs_dir.is_dir() else 0,
        "timeline": rec.events,
    }


def main(argv: list[str]) -> int:
    """Print the report as JSON on one line."""
    tmp = Path(argv[0])
    tmp.mkdir(parents=True, exist_ok=True)
    port = int(argv[1]) if len(argv) > 1 else free_port()
    print(json.dumps(asyncio.run(measure(tmp, port))))
    return 0


if __name__ == "__main__":  # pragma: no cover - invoked as a subprocess
    raise SystemExit(main(sys.argv[1:]))
