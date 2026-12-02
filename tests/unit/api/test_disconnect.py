"""A disconnected run must not overlap the next one.

Graph nodes are synchronous. LangGraph runs them on worker threads, and an agent's provider
call goes through ``run_async`` onto a thread of its own, so cancelling the request cancels the
async side and nothing else: **a running thread cannot be interrupted.** A run gate released
when the handler was cancelled was therefore released while the abandoned run's threads were
still calling the provider, and the next run — admitted immediately — doubled the concurrency
limit the gate exists to enforce.

Measured before the fix, with a chat model that sleeps 0.5 s per call and a limit of two: the
client went away at 0.155 s, the gate was free at 0.213 s, the next run's first call started at
0.235 s, the abandoned run's last call ended at 1.158 s — 0.92 s of overlap, with **four** calls
in flight. The gate now belongs to the run rather than to the request, so it is released when
the work ends; the client is gone, the next run waits.

Each case runs in a subprocess (``disconnect_run.py`` says why) so that a run which fails to
end is a timeout the parent can report rather than a suite that hangs at exit.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

RUNNER = "tests.unit.api.disconnect_run"

RUN_TIMEOUT_SECONDS = 90.0
"""How long the measurement may take before it is declared hung.

Two runs of seven 0.5 s calls, plus interpreter start-up, is about six seconds. This is a wide
margin rather than a budget; it only has to be shorter than forever.
"""


@pytest.fixture(scope="module")
def measurement(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One disconnect-then-run measurement, shared by the assertions below.

    Module-scoped because it starts a server and makes fourteen half-second provider calls;
    each assertion looks at a different part of the same timeline.
    """
    directory = tmp_path_factory.mktemp("disconnect")
    completed = subprocess.run(
        [sys.executable, "-m", RUNNER, str(directory)],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_SECONDS,
        cwd=Path.cwd(),
        env={"PYTHONPATH": "src:.", "PATH": "/usr/bin:/bin", "LLM_PROVIDER": "fake"},
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(f"the measurement failed:\n{completed.stderr[-3000:]}")
    lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    assert lines, f"no report on stdout:\n{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}"
    return dict(json.loads(lines[-1]))


def test_the_abandoned_run_really_does_keep_working(measurement: dict[str, Any]) -> None:
    """Without this, the rest of the file would be asserting about a run that had stopped.

    The threads cannot be interrupted, so the run goes on. That is not the bug — the bug was
    releasing the gate as though it had not.
    """
    assert measurement["run1_calls_started_after_disconnect"] > 0, (
        "the client left before the run's remaining calls, which is what makes this a test"
    )
    assert measurement["calls_run1"] == 7, "the abandoned run ran to the end"
    assert measurement["stored_documents"] == 2, (
        "its document was stored, so the work was not thrown away — it just has no client"
    )


def test_the_gate_is_held_until_the_work_has_actually_finished(
    measurement: dict[str, Any],
) -> None:
    """``/health`` reports busy until the threads stop, not until the client goes."""
    released = measurement["gate_released_at"]
    assert released is not None, "the gate was never released"
    assert released >= measurement["run1_last_call_ended"], (
        f"the gate was free at {released}s while the abandoned run was still calling the "
        f"provider until {measurement['run1_last_call_ended']}s"
    )


def test_the_next_runs_first_call_starts_after_the_last_one_of_the_old_run(
    measurement: dict[str, Any],
) -> None:
    """The assertion the whole file is for: no call from two runs is ever in flight at once."""
    assert measurement["run2_first_call_started"] >= measurement["run1_last_call_ended"], (
        f"the second run called the provider at {measurement['run2_first_call_started']}s "
        f"while the abandoned run was still calling it until "
        f"{measurement['run1_last_call_ended']}s"
    )


def test_the_concurrency_limit_is_never_exceeded_across_the_two_runs(
    measurement: dict[str, Any],
) -> None:
    """Two clients of two would permit four. A provider's rate limit is per key, not per run."""
    assert measurement["max_in_flight"] <= measurement["concurrency_limit"], (
        f"{measurement['max_in_flight']} calls were in flight against a limit of "
        f"{measurement['concurrency_limit']}"
    )


def test_the_second_run_still_succeeds(measurement: dict[str, Any]) -> None:
    """Waiting is the cost; failing would not be acceptable."""
    assert measurement["second_run_status"] == 200
    assert measurement["second_run_verdict"] in {"approved", "needs_review"}
    assert measurement["calls_run2"] == 7, "it made its own calls rather than reusing a cache"
