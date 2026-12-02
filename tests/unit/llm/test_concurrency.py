"""The concurrency limit, exercised through the real graph.

The three prose agents share one ``LLMClient``, and LangGraph runs them in the same superstep
on separate threads, each with its own event loop. That is the arrangement a real run uses, so
it is the arrangement the limit has to hold under — and it is not something a single-threaded
test of the client can discover: before #43 the limit was an ``asyncio.Semaphore``, which
cannot be awaited from more than one loop, and a run with three agents and a limit of two
never finished.

Each test runs the graph in a subprocess (``slow_run.py`` says why) against a chat model that
sleeps for a second per call, so a limit that deadlocks shows up as a timeout and a limit that
is applied per loop shows up as too many calls in flight at once.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

RUN_TIMEOUT_SECONDS = 20.0
"""How long a run may take before it is declared hung.

A healthy run takes a few seconds, almost all of it interpreter start-up, so this is a wide
margin rather than a tight budget. It only has to be shorter than forever.
"""

CALL_SECONDS = 0.2
"""What one fake provider call costs inside the subprocess. Mirrors ``slow_run.CALL_SECONDS``."""

RUNNER = "tests.unit.llm.slow_run"


def run_with_limit(limit: int, cache_dir: Path) -> dict[str, Any]:
    """Run the whole graph at one concurrency limit, failing if it hangs.

    ``PYTHONPATH`` carries both the package and the repository root, because the runner is a
    test module and pytest's own path setup does not reach a subprocess.
    """
    completed = subprocess.run(
        [sys.executable, "-m", RUNNER, str(limit), str(cache_dir)],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_SECONDS,
        env={"PYTHONPATH": "src:.", "PATH": "/usr/bin:/bin", "LLM_PROVIDER": "fake"},
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(f"the run failed at LLM_MAX_CONCURRENCY={limit}:\n{completed.stderr[-2000:]}")
    return dict(json.loads(completed.stdout.strip().splitlines()[-1]))


def report(limit: int, cache_dir: Path) -> dict[str, Any]:
    """One run's report, or a failure naming the deadlock."""
    try:
        return run_with_limit(limit, cache_dir)
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"the graph did not finish within {RUN_TIMEOUT_SECONDS:g}s at "
            f"LLM_MAX_CONCURRENCY={limit}. Three agents share one LLMClient and the limit "
            "deadlocked: it is not shared correctly across threads and event loops."
        )


# ==========================================================================================
# The limit must not deadlock
# ==========================================================================================


@pytest.mark.parametrize("limit", [1, 2])
def test_the_graph_finishes_at_every_limit(limit: int, tmp_path: Path) -> None:
    """Three agents share one client; a limit below three must still let the run complete.

    This is the regression test for the deadlock. With an ``asyncio.Semaphore`` shared between
    the agents' separate loops, the third agent waited on a future belonging to another loop
    and the run never finished.
    """
    found = report(limit, tmp_path / f"cache-{limit}")

    assert found["calls"] >= 3, "at least one call per prose agent"
    assert found["elapsed"] < RUN_TIMEOUT_SECONDS
    # The agents really did run on separate threads with separate loops, which is what makes
    # this a cross-thread test rather than a restatement of the client's unit tests.
    assert found["threads"] > 1
    assert found["loops"] > 1


@pytest.mark.parametrize("limit", [1, 2])
def test_the_limit_is_global_not_per_loop(limit: int, tmp_path: Path) -> None:
    """At most ``LLM_MAX_CONCURRENCY`` calls in flight in total, however many loops there are.

    A per-loop limit would let each of the three threads hold its own allowance and so
    multiply the limit by three. The count is taken inside the provider call, where the real
    cost is, so it measures what the limit is for.
    """
    found = report(limit, tmp_path / f"cache-{limit}")

    assert found["calls"] > limit, "the limit has to be reached for the test to mean anything"
    assert found["max_in_flight"] <= limit, (
        f"{found['max_in_flight']} calls were in flight at once with a limit of {limit}"
    )


def test_a_limit_of_three_lets_all_three_agents_run_at_once(tmp_path: Path) -> None:
    """With room for all three, they overlap: the limit throttles and never serialises.

    A limit that was accidentally applied one call at a time would still finish, and would
    still respect ``max_in_flight <= limit``, so the overlap is asserted too: the run must
    take less than the time its calls would take back to back.
    """
    found = report(3, tmp_path / "cache-3")

    assert found["max_in_flight"] == 3
    assert found["elapsed"] < found["calls"] * CALL_SECONDS, "the calls overlapped"


# ==========================================================================================
# Every holder of a client goes through the same gate
# ==========================================================================================


def test_every_structured_call_passes_through_the_gate() -> None:
    """``structured`` is the only way to reach a provider, and it holds the gate.

    Every component that talks to an LLM — the three prose agents, the auditor, the claim
    judge and the compliance reviewer — does so by calling ``LLMClient.structured``. So the
    limit covers all of them by construction, and this test pins that: a second path to a
    provider, added later and bypassing the gate, would make the limit a suggestion.
    """
    import inspect

    from sds_agent.llm import client as client_module
    from sds_agent.llm.client import CallGate, LLMClient

    assert "async with self._gate" in inspect.getsource(LLMClient.structured)
    assert isinstance(LLMClient()._gate, CallGate)

    # Every provider invocation in the module must sit inside ``_ask``, which ``structured``
    # calls from inside the gate. An ``ainvoke`` anywhere else would be an ungated call.
    module_lines, module_start = inspect.getsourcelines(client_module)
    ask_lines, ask_start = inspect.getsourcelines(LLMClient._ask)
    ask_range = range(ask_start, ask_start + len(ask_lines))
    invocations = [
        module_start + offset for offset, line in enumerate(module_lines) if ".ainvoke(" in line
    ]

    assert invocations, "the client must invoke a provider somewhere"
    assert all(line in ask_range for line in invocations), (
        f"a provider is invoked outside _ask, at line(s) "
        f"{[line for line in invocations if line not in ask_range]}"
    )


def test_the_gate_is_not_an_asyncio_primitive() -> None:
    """The regression guard: an asyncio semaphore here is the bug, not an implementation detail."""
    import asyncio

    from sds_agent.llm.client import CallGate, LLMClient

    gate = LLMClient()._gate
    assert isinstance(gate, CallGate)
    assert not isinstance(getattr(gate, "_semaphore", None), asyncio.Semaphore)


# ==========================================================================================
# Cancellation must not cost a slot
# ==========================================================================================

CANCEL_TIMEOUT_SECONDS = 2.0
"""How long the third call may wait before the gate is declared to have leaked a slot."""


@pytest.mark.asyncio
async def test_a_cancelled_waiter_does_not_keep_the_slot() -> None:
    """A waiter that is cancelled must leave the limit exactly as it found it.

    #14 cancels in-flight work when an SSE client disconnects, and a run under a timeout
    cancels too, so this is a real path rather than a theoretical one. If a cancelled waiter
    could end up holding a slot nobody releases, the limit would shrink by one for the life of
    the process and a long-lived server would eventually stop making calls at all.

    Three calls, one slot. The first holds it, the second is cancelled while waiting, the
    first finishes, and the third must then be able to get in.
    """
    import asyncio

    from sds_agent.llm.client import CallGate

    gate = CallGate(1)
    holding = asyncio.Event()
    may_finish = asyncio.Event()

    async def first() -> None:
        """Take the only slot and hold it until told to let go."""
        async with gate:
            holding.set()
            await may_finish.wait()

    async def waiter() -> None:
        """Queue for the slot. This task is cancelled before it ever gets one."""
        async with gate:
            raise AssertionError("the cancelled waiter must never acquire the slot")

    holder = asyncio.create_task(first())
    await asyncio.wait_for(holding.wait(), timeout=CANCEL_TIMEOUT_SECONDS)

    second = asyncio.create_task(waiter())
    await asyncio.sleep(0.05)  # long enough for it to be queued on the gate
    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second

    may_finish.set()
    await holder

    async def third() -> None:
        """The slot the cancelled waiter did not take must still be available."""
        async with gate:
            return None

    await asyncio.wait_for(third(), timeout=CANCEL_TIMEOUT_SECONDS)


@pytest.mark.asyncio
async def test_the_gate_still_limits_after_a_cancellation() -> None:
    """The limit is intact afterwards, not merely non-zero.

    Getting one call through proves a slot came back. This proves exactly one did: a gate that
    released more than it held would be a bounded semaphore raising ValueError, and one that
    released fewer would be the leak.
    """
    import asyncio

    from sds_agent.llm.client import CallGate

    gate = CallGate(2)
    cancelled = asyncio.create_task(_hold(gate, asyncio.Event()))
    await asyncio.sleep(0.05)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled

    in_flight = 0
    peak = 0

    async def call() -> None:
        """One call that notices how many of its peers are in flight beside it."""
        nonlocal in_flight, peak
        async with gate:
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1

    await asyncio.wait_for(
        asyncio.gather(*(call() for _ in range(5))), timeout=CANCEL_TIMEOUT_SECONDS
    )
    assert peak == 2, f"the limit is {peak} after a cancellation, not 2"


async def _hold(gate: Any, forever: Any) -> None:
    """Hold the gate until an event that is never set."""
    async with gate:
        await forever.wait()


def test_the_two_call_cost_constants_agree() -> None:
    """The subprocess owns the delay; this module only mirrors it for its assertions."""
    from tests.unit.llm import slow_run

    assert CALL_SECONDS == slow_run.CALL_SECONDS
