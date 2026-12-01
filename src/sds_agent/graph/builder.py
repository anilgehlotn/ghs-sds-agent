"""Wire the nodes into the graph, and run it.

The shape is fixed in code and inspectable — ``docs/graph.mmd`` is drawn from this very graph.
The one conditional edge is the retry router, which can only send the run back to an agent or
forward to the auditor.

::

    validate_input -> resolve_substances -> classify -> identification_hazards
        -> [emergency_response | handling_exposure | tox_eco_reg]   (parallel)
        -> verify -> (retry one or more agents | auditor)
        -> auditor -> supervisor_final -> assemble
"""

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from sds_agent.agents.base import DEFAULT_AGENTS, FANOUT_AGENT_NAMES, SectionAgent
from sds_agent.data.snapshot import SNAPSHOT_PATH
from sds_agent.graph.events import StreamEvent
from sds_agent.graph.nodes import (
    SubstanceProvider,
    Verifier,
    auditor,
    classify,
    make_agent_node,
    make_assemble,
    make_resolve_substances,
    make_supervisor_final,
    make_verify,
    no_issues,
    route_after_verify,
    snapshot_provider,
    validate_input,
)
from sds_agent.graph.state import SDSState
from sds_agent.models import MixtureInput, SafetyDataSheet

LEAD_AGENT_NAME = "identification_hazards"
"""The agent that must finish before the other three may start."""

NODE_ORDER = (
    "validate_input",
    "resolve_substances",
    "classify",
    LEAD_AGENT_NAME,
    *FANOUT_AGENT_NAMES,
    "verify",
    "auditor",
    "supervisor_final",
    "assemble",
)
"""Every node, in the order a run without retries visits them."""


def build_graph(
    *,
    substance_provider: SubstanceProvider | None = None,
    agents: Sequence[SectionAgent] | None = None,
    verifier: Verifier | None = None,
    snapshot_path: Path | str = SNAPSHOT_PATH,
) -> Any:
    """Compile the graph.

    Every collaborator is injectable, which is what lets the tests drive the retry path with a
    verifier that fails on demand and no network anywhere.
    """
    chosen = tuple(agents) if agents is not None else DEFAULT_AGENTS
    by_name = {agent.name: agent for agent in chosen}
    lead = by_name.get(LEAD_AGENT_NAME)
    if lead is None:
        raise ValueError(
            f"no agent named {LEAD_AGENT_NAME!r}; it writes Sections 1-3, which the rest "
            "of the document is built around"
        )
    followers = [agent for agent in chosen if agent.name != LEAD_AGENT_NAME]

    graph = StateGraph(SDSState)
    graph.add_node("validate_input", validate_input)
    graph.add_node(
        "resolve_substances",
        make_resolve_substances(substance_provider or snapshot_provider(snapshot_path)),
    )
    graph.add_node("classify", classify)
    for agent in chosen:
        graph.add_node(agent.name, make_agent_node(agent))
    graph.add_node("verify", make_verify(verifier or no_issues, chosen))
    graph.add_node("auditor", auditor)
    graph.add_node("supervisor_final", make_supervisor_final(chosen))
    graph.add_node("assemble", make_assemble(chosen, snapshot_path))

    graph.add_edge(START, "validate_input")
    graph.add_edge("validate_input", "resolve_substances")
    graph.add_edge("resolve_substances", "classify")
    graph.add_edge("classify", LEAD_AGENT_NAME)
    # Parallel edges, so the three run in one superstep rather than in sequence.
    for agent in followers:
        graph.add_edge(LEAD_AGENT_NAME, agent.name)
        graph.add_edge(agent.name, "verify")
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        [*(agent.name for agent in followers), LEAD_AGENT_NAME, "auditor"],
    )
    graph.add_edge("auditor", "supervisor_final")
    graph.add_edge("supervisor_final", "assemble")
    graph.add_edge("assemble", END)
    return graph.compile()


def _finished(final: dict[str, Any] | SDSState) -> SafetyDataSheet:
    """Pull the document out of a finished run, or say why there is none."""
    sds = final.get("sds") if isinstance(final, dict) else final.sds
    if sds is None:
        raise RuntimeError("the graph finished without assembling a safety data sheet")
    return sds


def run_sds(
    mixture_input: MixtureInput,
    *,
    substance_provider: SubstanceProvider | None = None,
    agents: Sequence[SectionAgent] | None = None,
    verifier: Verifier | None = None,
    snapshot_path: Path | str = SNAPSHOT_PATH,
) -> SafetyDataSheet:
    """Run one mixture through the graph and return the finished document."""
    compiled = build_graph(
        substance_provider=substance_provider,
        agents=agents,
        verifier=verifier,
        snapshot_path=snapshot_path,
    )
    return _finished(compiled.invoke(SDSState(input=mixture_input)))


def final_state(
    mixture_input: MixtureInput,
    *,
    substance_provider: SubstanceProvider | None = None,
    agents: Sequence[SectionAgent] | None = None,
    verifier: Verifier | None = None,
    snapshot_path: Path | str = SNAPSHOT_PATH,
) -> SDSState:
    """Run one mixture and return the whole final state, not only the document.

    The retry counts and the issue list are part of what a run produced, and a caller checking
    how a run behaved needs them.
    """
    compiled = build_graph(
        substance_provider=substance_provider,
        agents=agents,
        verifier=verifier,
        snapshot_path=snapshot_path,
    )
    return SDSState.model_validate(compiled.invoke(SDSState(input=mixture_input)))


async def stream_sds(
    mixture_input: MixtureInput,
    *,
    substance_provider: SubstanceProvider | None = None,
    agents: Sequence[SectionAgent] | None = None,
    verifier: Verifier | None = None,
    snapshot_path: Path | str = SNAPSHOT_PATH,
) -> AsyncIterator[StreamEvent]:
    """Run one mixture, yielding progress events as they happen.

    Two LangGraph streams are merged: the custom one the nodes write to, which is where
    ``node_started``, ``retry`` and ``validation_failed`` come from, and the update stream,
    which says what each node wrote and so yields ``node_finished`` and ``section_ready``.
    """
    compiled = build_graph(
        substance_provider=substance_provider,
        agents=agents,
        verifier=verifier,
        snapshot_path=snapshot_path,
    )
    yield StreamEvent(
        type="run_started",
        message=f"classifying a mixture of {len(mixture_input.components)} component(s)",
        data={"components": [c.iupac_name for c in mixture_input.components]},
    )

    sheet: SafetyDataSheet | None = None
    try:
        async for mode, payload in compiled.astream(
            SDSState(input=mixture_input), stream_mode=["custom", "updates"]
        ):
            if mode == "custom":
                yield StreamEvent.model_validate(payload)
                continue
            for node, update in (payload or {}).items():
                for event in _update_events(node, update):
                    yield event
                if isinstance(update, dict) and update.get("sds") is not None:
                    sheet = update["sds"]
    except Exception as error:  # noqa: BLE001 - reported as an event, then re-raised
        yield StreamEvent(
            type="error",
            message=f"{type(error).__name__}: {error}",
            data={"error_type": type(error).__name__},
        )
        raise

    yield StreamEvent(
        type="run_finished",
        message="run finished",
        data={
            "passed": bool(sheet and sheet.compliance.passed),
            "sections": len(sheet.section_status) if sheet else 0,
        },
    )


def _update_events(node: str, update: Any) -> list[StreamEvent]:
    """The events one node's state update implies."""
    events = [StreamEvent(type="node_finished", node=node, message=f"{node} finished", data={})]
    if isinstance(update, dict):
        for number in sorted(update.get("sections") or {}):
            events.append(
                StreamEvent(
                    type="section_ready",
                    node=node,
                    section=number,
                    message=f"section {number} written",
                )
            )
    return events


def draw_mermaid(path: Path | str = Path("docs/graph.mmd")) -> Path:
    """Write the compiled graph as a mermaid diagram, drawn from the graph itself."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(build_graph().get_graph().draw_mermaid(), encoding="utf-8")
    return file_path
