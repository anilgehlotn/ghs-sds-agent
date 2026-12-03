"""The progress stream: which events a run emits, and in what order.

These event names cross the SSE boundary in #14, so the tests pin the names as much as the
behaviour.
"""

import pytest

from sds_agent.graph import NODE_ORDER, StreamEvent, stream_sds
from sds_agent.graph.events import EventType
from sds_agent.models import MixtureInput
from tests.unit.graph.conftest import RecordingAgent, failing_verifier

pytestmark = pytest.mark.asyncio


async def collect(mixture: MixtureInput, **kwargs: object) -> list[StreamEvent]:
    """Every event one run emits, in order."""
    return [event async for event in stream_sds(mixture, **kwargs)]  # type: ignore[arg-type]


async def test_a_run_starts_and_finishes(mixture: MixtureInput) -> None:
    """The stream is bracketed by exactly one run_started and one run_finished."""
    events = await collect(mixture)
    assert events[0].type == "run_started"
    assert events[-1].type == "run_finished"
    assert [event.type for event in events].count("run_started") == 1
    assert [event.type for event in events].count("run_finished") == 1


async def test_every_node_reports_starting_and_finishing(mixture: MixtureInput) -> None:
    """No node runs silently, which is what the progress display depends on."""
    events = await collect(mixture)
    started = {event.node for event in events if event.type == "node_started"}
    finished = {event.node for event in events if event.type == "node_finished"}
    assert started == set(NODE_ORDER)
    assert finished == set(NODE_ORDER)


async def test_a_node_starts_before_it_finishes(mixture: MixtureInput) -> None:
    """Order within a node is sensible even though three agents run at once."""
    events = await collect(mixture)
    for node in NODE_ORDER:
        first_start = next(
            index
            for index, event in enumerate(events)
            if event.type == "node_started" and event.node == node
        )
        first_finish = next(
            index
            for index, event in enumerate(events)
            if event.type == "node_finished" and event.node == node
        )
        assert first_start < first_finish, f"{node} finished before it started"


async def test_the_pipeline_order_is_respected(mixture: MixtureInput) -> None:
    """The sequential stretch of the graph appears in the stream in graph order."""
    events = await collect(mixture)
    order = [
        event.node for event in events if event.type == "node_started" and event.node is not None
    ]
    sequential = [
        "validate_input",
        "resolve_substances",
        "classify",
        "identification_hazards",
    ]
    positions = [order.index(node) for node in sequential]
    assert positions == sorted(positions)
    # Verification cannot begin until all three parallel agents have started.
    assert order.index("verify") > max(
        order.index(name) for name in ("emergency_response", "handling_exposure", "tox_eco_reg")
    )
    assert order.index("assemble") == len(order) - 1


async def test_each_section_is_announced_once(mixture: MixtureInput) -> None:
    """All sixteen sections report themselves ready, each exactly once."""
    events = await collect(mixture)
    ready = [event.section for event in events if event.type == "section_ready"]
    assert sorted(ready) == list(range(1, 17))


async def test_a_section_is_announced_by_the_agent_that_wrote_it(
    mixture: MixtureInput,
) -> None:
    """The event names the node, so a display can attribute the work."""
    events = await collect(mixture)
    owners = {event.section: event.node for event in events if event.type == "section_ready"}
    assert owners[2] == "identification_hazards"
    assert owners[4] == "emergency_response"
    assert owners[9] == "handling_exposure"
    assert owners[14] == "tox_eco_reg"


async def test_a_retry_is_announced(
    mixture: MixtureInput, recording_agents: list[RecordingAgent]
) -> None:
    """A retry is visible in the stream, naming the agent and the attempt."""
    verifier, _ = failing_verifier(section=4, times=1)
    events = await collect(mixture, agents=recording_agents, verifier=verifier)

    retries = [event for event in events if event.type == "retry"]
    assert len(retries) == 1
    assert retries[0].node == "emergency_response"
    assert retries[0].data["attempt"] == 1
    assert retries[0].data["rule_ids"] == ["test.always_fails"]


async def test_a_retry_shows_the_agent_running_again(
    mixture: MixtureInput, recording_agents: list[RecordingAgent]
) -> None:
    """The retried agent starts twice; the others once."""
    verifier, _ = failing_verifier(section=4, times=1)
    events = await collect(mixture, agents=recording_agents, verifier=verifier)
    starts = [event.node for event in events if event.type == "node_started"]

    assert starts.count("emergency_response") == 2
    assert starts.count("handling_exposure") == 1
    assert starts.count("tox_eco_reg") == 1
    # The retry is announced before the agent runs again.
    retry_at = next(index for index, e in enumerate(events) if e.type == "retry")
    second_start = [
        index
        for index, e in enumerate(events)
        if e.type == "node_started" and e.node == "emergency_response"
    ][1]
    assert retry_at < second_start


async def test_no_retry_is_announced_on_a_clean_run(mixture: MixtureInput) -> None:
    """Nothing failed, so nothing reports a retry."""
    events = await collect(mixture)
    assert not [event for event in events if event.type == "retry"]


async def test_a_validation_failure_is_announced() -> None:
    """The input problem is on the stream, not only in the finished document."""
    mixture = MixtureInput(components=[{"iupac_name": "ethanol"}])  # type: ignore[list-item]
    events = await collect(mixture)
    failures = [event for event in events if event.type == "validation_failed"]
    assert len(failures) == 1
    assert failures[0].node == "validate_input"
    assert "concentration" in failures[0].message
    assert events[-1].type == "run_finished"


async def test_the_finish_event_reports_the_verdict(mixture: MixtureInput) -> None:
    """A consumer can tell from the last event what became of the run.

    The payload grew in #14, which serves this stream over SSE: ``passed`` alone could not
    tell ``approved`` from ``needs_review``, and a stream consumer had to fetch the finished
    document to find out — see ``finish_data``. The two are different claims and both are
    here, beside the three ways a component can have counted for nothing.
    """
    clean = await collect(mixture)
    assert clean[-1].data == {
        "passed": True,
        "status": "approved",
        # Empty on every run that finished. It carries a short, safe sentence only when a
        # run produced nothing at all, where the status is ``failed`` and never ``unknown``.
        "reason": "",
        "sections": 16,
        "unidentified_components": [],
        "components_without_concentration": [],
        "components_without_hazard_data": [],
    }

    verifier, _ = failing_verifier(section=4, times=99)
    failed = await collect(mixture, verifier=verifier)
    assert failed[-1].data["passed"] is False
    assert failed[-1].data["status"] == "needs_review"


async def test_the_finish_event_names_a_component_that_counted_for_nothing() -> None:
    """The name the supplier used, on the stream, without fetching the document.

    "hydrogen chloride" is the name on the supplier SDS; the resolver knows the systematic
    "chlorane". A UI showing only progress events must still be able to say that the hazards
    it is about to display are incomplete.
    """
    mixture = MixtureInput(
        components=[
            {"iupac_name": "hydrogen chloride", "concentration_pct": 11.5},  # type: ignore[list-item]
            {"iupac_name": "oxidane", "concentration_pct": 88.5},  # type: ignore[list-item]
        ]
    )
    events = await collect(mixture)
    assert events[-1].data["status"] == "needs_review"
    assert events[-1].data["unidentified_components"] == ["hydrogen chloride"]


async def test_a_streamed_run_can_hand_back_its_finished_state(mixture: MixtureInput) -> None:
    """The API renders the document from the run it streamed, not from a second run."""
    from sds_agent.graph import RunCapture

    capture = RunCapture()
    events = [event async for event in stream_sds(mixture, capture=capture)]

    assert events[-1].type == "run_finished"
    assert capture.state is not None
    assert capture.state.sds is not None
    assert capture.state.final_compliance is not None
    assert capture.state.classification is not None


async def test_an_error_is_announced_and_then_raised(mixture: MixtureInput) -> None:
    """A crash is reported on the stream before it propagates, so a client sees why."""

    class Exploding:
        """An agent that fails the way a real one might."""

        name = "tox_eco_reg"
        owned_sections = (11, 12, 13, 14, 15, 16)

        def run(self, state: object, feedback: object = None) -> dict[int, object]:
            """Fail."""
            raise RuntimeError("model unavailable")

    from sds_agent.agents.base import default_agents

    agents = [a for a in default_agents() if a.name != "tox_eco_reg"] + [Exploding()]
    seen: list[StreamEvent] = []
    with pytest.raises(RuntimeError, match="model unavailable"):
        async for event in stream_sds(mixture, agents=agents):
            seen.append(event)

    assert seen[-1].type == "error"
    assert "model unavailable" in seen[-1].message
    assert seen[-1].data["error_type"] == "RuntimeError"


async def test_every_event_type_is_declared(mixture: MixtureInput) -> None:
    """No event escapes with a type the public contract does not list."""
    declared = set(EventType.__args__)  # type: ignore[attr-defined]
    verifier, _ = failing_verifier(section=4, times=1)
    events = await collect(mixture, verifier=verifier)
    assert {event.type for event in events} <= declared


async def test_events_serialise_for_transport(mixture: MixtureInput) -> None:
    """#14 sends these over SSE, so each one must survive JSON."""
    events = await collect(mixture)
    for event in events:
        assert StreamEvent.model_validate_json(event.model_dump_json()) == event
