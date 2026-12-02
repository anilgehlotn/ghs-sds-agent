"""One whole graph run against a chat model that sleeps, reporting what overlapped.

Run as a subprocess by ``test_concurrency.py``, and that is deliberate. A run whose
concurrency limit deadlocks cannot be abandoned in-process: the threads are blocked inside
LangGraph, and ``ThreadPoolExecutor`` joins its workers at interpreter exit, so a test that
merely stopped waiting would hang the whole suite at the end instead of failing. In a
subprocess a deadlock is a timeout the parent can kill and report.

::

    python -m tests.unit.llm.slow_run <limit> <cache_dir>

prints one JSON object: the calls made, the greatest number in flight at once, how many event
loops and threads they arrived on, and how long the run took.
"""

import asyncio
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from sds_agent.agents.auditor import Auditor
from sds_agent.agents.base import default_agents
from sds_agent.agents.grounding import Grounding
from sds_agent.agents.outputs import ProseField
from sds_agent.config import Settings
from sds_agent.graph import final_state
from sds_agent.llm.client import LLMClient
from sds_agent.models import Component, MixtureInput

MIXTURE = Path("eval/mixtures/m1_ethanol_70.yaml")

CALL_SECONDS = 0.2
"""How long one fake provider call takes.

Short enough that the whole file runs in seconds, long enough that overlap is unambiguous: it
is two hundred times the gate's poll interval, so a limit that serialises the calls and a
limit that lets them overlap are far apart in the measured elapsed time. Hang detection does
not depend on this number at all — a deadlocked run never finishes, whatever the delay.
"""

NO_DATA = "No data available."
"""What the fake answers with.

A stated absence needs no citation, so prose validation accepts it without inventing one. It
does leave fields blank that L2 requires for a flammable mixture, so two of the three agents
exhaust their retries: a run makes seven calls over three supersteps rather than three in one.
That is better for this test than a clean answer would be — the limit is crossed repeatedly,
on three threads and seven event loops.
"""


@dataclass
class SlowChatModel:
    """A chat model that sleeps, and counts how many calls are in flight at once.

    The counters are guarded by a lock because the calls arrive on different threads, which is
    the whole point: an in-flight count above the limit means the limit is per-loop rather
    than global, and a run that never finishes means the limit deadlocked.
    """

    delay: float = CALL_SECONDS
    in_flight: int = 0
    max_in_flight: int = 0
    calls: int = 0
    loops: set[int] = field(default_factory=set)
    threads: set[int] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def with_structured_output(self, schema: type) -> "SlowStructuredModel":
        """Bind an output schema, as the LangChain integrations do."""
        return SlowStructuredModel(parent=self, schema=schema)

    def _enter(self) -> None:
        """Record one call starting."""
        with self._lock:
            self.calls += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.threads.add(threading.get_ident())
            self.loops.add(id(asyncio.get_running_loop()))

    def _exit(self) -> None:
        """Record one call finishing."""
        with self._lock:
            self.in_flight -= 1

    def report(self, elapsed: float) -> dict[str, Any]:
        """What the parent process asserts on."""
        return {
            "calls": self.calls,
            "max_in_flight": self.max_in_flight,
            "loops": len(self.loops),
            "threads": len(self.threads),
            "elapsed": round(elapsed, 3),
        }


@dataclass
class SlowStructuredModel:
    """The structured-output view of a :class:`SlowChatModel`."""

    parent: SlowChatModel
    schema: type

    async def ainvoke(self, messages: Any) -> Any:
        """Sleep, then answer with a stated absence in the shape the agent asked for."""
        self.parent._enter()
        try:
            await asyncio.sleep(self.parent.delay)
        finally:
            self.parent._exit()
        return stated_absence(self.schema)


def stated_absence(schema: type) -> Any:
    """An instance of one agent's output schema whose every field says it has no data."""
    values: dict[str, Any] = {}
    for name, info in schema.model_fields.items():
        annotation = str(info.annotation)
        values[name] = [] if "list" in annotation else ProseField(text=NO_DATA, citation_ids=[])
    return schema(**values)


def mixture() -> MixtureInput:
    """One evaluation mixture as graph input."""
    payload = yaml.safe_load(MIXTURE.read_text(encoding="utf-8"))
    return MixtureInput(components=[Component(**component) for component in payload["components"]])


def run(limit: int, cache_dir: Path) -> dict[str, Any]:
    """Run the graph once with one shared client, as a real run has one.

    ``LLM_MODE=live`` so the cache cannot answer instead of the provider, and the cache goes
    to a temporary directory so a previous run's answers cannot leak in either.
    """
    chat = SlowChatModel()
    client = LLMClient(
        settings=Settings(
            LLM_PROVIDER="fake",
            LLM_MODEL="slow-fake-1",
            LLM_MODE="live",
            LLM_MAX_CONCURRENCY=limit,
        ),
        cache_dir=cache_dir,
        chat_model=chat,
    )
    agents = default_agents(client=client, grounding=Grounding())

    started = time.monotonic()
    state = final_state(mixture(), agents=agents, reviewer=Auditor(client=None))
    elapsed = time.monotonic() - started
    if state.sds is None:
        raise SystemExit("the run finished without a document")
    report = chat.report(elapsed)
    report["retries"] = dict(sorted(state.retry_counts.items()))
    return report


def main(argv: list[str]) -> int:
    """Print the report as JSON on one line."""
    limit = int(argv[0])
    cache_dir = Path(argv[1])
    print(json.dumps(run(limit, cache_dir)))
    return 0


if __name__ == "__main__":  # pragma: no cover - invoked as a subprocess
    raise SystemExit(main(sys.argv[1:]))
