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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from sds_agent.agents.base import FANOUT_AGENT_NAMES, SectionAgent, default_agents
from sds_agent.agents.grounding import default_grounding
from sds_agent.config import Settings
from sds_agent.data.snapshot import SNAPSHOT_PATH
from sds_agent.graph.events import StreamEvent
from sds_agent.graph.nodes import (
    SubstanceProvider,
    Verifier,
    classify,
    make_agent_node,
    make_assemble,
    make_auditor,
    make_resolve_substances,
    make_supervisor_final,
    make_verify,
    route_after_verify,
    snapshot_provider,
    standard_verifier,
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


def configured_agents(
    settings: Settings | None = None, *, grounding: Any = None
) -> tuple[SectionAgent, ...]:
    """The agents the current settings call for.

    A hosted provider is checked before anything is built, so a missing key is an error here
    rather than three quarters of the way through a run. ``template`` needs no key and no
    network: the prose agents then write from the statements the rule engine selected.

    ``grounding`` left unset means the built Purple Book index, which is what a normal run
    should have: an agent given no passages can cite nothing but statement codes. A caller
    with its own retriever — or a test that wants none — passes one.
    """
    from sds_agent.llm.client import LLMClient
    from sds_agent.llm.providers import NO_KEY_PROVIDERS, check_configuration

    active = settings or Settings()
    check_configuration(active)
    client = None if active.LLM_PROVIDER in NO_KEY_PROVIDERS else LLMClient(settings=active)
    return default_agents(
        client=client, grounding=grounding if grounding is not None else default_grounding()
    )


def grounding_of(agents: Sequence[SectionAgent]) -> Any:
    """The grounding the given agents are already holding.

    Injected agents bring their own, and reading it off them is what keeps one run from
    having two answers to "was the book open?" — the manifest reports this object, and the
    L3 verification of the finished document checks citations against the same index the
    agents retrieved from.
    """
    from sds_agent.agents.grounding import Grounding

    held = [
        found
        for agent in agents
        if isinstance(found := getattr(agent, "grounding", None), Grounding)
    ]
    available = [found for found in held if found.available]
    # An unavailable one is still returned when that is all there is, because it carries the
    # reason there are no passages, and that reason is what the manifest has to print.
    for candidate in (*available, *held):
        return candidate
    return Grounding(retriever=None, unavailable_reason="no agent was given any grounding")


def _verification(ground: Any) -> Any:
    """The L3 settings for a run, pointed at the same index the agents retrieved from.

    Without this, L3 could parse a Purple Book citation but not check that the provision
    exists, and said so once as a warning. With the index wired in, a citation that names a
    section the book does not have, or gives the wrong page for one it does, is an error that
    sends the agent back.
    """
    from sds_agent.verification.verifier import VerificationSettings

    return VerificationSettings(retriever=getattr(ground, "retriever", None))


def _reviewer(settings: Settings | None = None) -> Any:
    """The optional L5 model review: one only when a provider key is configured.

    Template mode is the default and needs no key, so the usual answer is None and the L5
    report records that the review was skipped.
    """
    from sds_agent.verification.compliance import configured_reviewer

    return configured_reviewer(settings)


def configured_auditor(settings: Settings | None = None) -> Any:
    """The auditor the current settings call for.

    It shares the provider configuration with the agents but not their client: the audit is a
    separate conversation with its own prompt, and mixing them would put the writers' context
    in front of the reviewer.
    """
    from sds_agent.agents.auditor import Auditor
    from sds_agent.llm.client import LLMClient
    from sds_agent.llm.providers import NO_KEY_PROVIDERS, check_configuration

    active = settings or Settings()
    check_configuration(active)
    client = None if active.LLM_PROVIDER in NO_KEY_PROVIDERS else LLMClient(settings=active)
    return Auditor(client=client)


def build_graph(
    *,
    substance_provider: SubstanceProvider | None = None,
    agents: Sequence[SectionAgent] | None = None,
    verifier: Verifier | None = None,
    snapshot_path: Path | str = SNAPSHOT_PATH,
    settings: Settings | None = None,
    grounding: Any = None,
    reviewer: Any = None,
    compliance_reviewer: Any = None,
    verification: Any = None,
) -> Any:
    """Compile the graph.

    Every collaborator is injectable, which is what lets the tests drive the retry path with a
    verifier that fails on demand and no network anywhere.
    """
    if agents is None:
        ground = grounding if grounding is not None else default_grounding()
        chosen = configured_agents(settings, grounding=ground)
    else:
        chosen = tuple(agents)
        ground = grounding if grounding is not None else grounding_of(chosen)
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
    graph.add_node(
        "verify",
        make_verify(
            verifier or standard_verifier(chosen, verification or _verification(ground)), chosen
        ),
    )
    graph.add_node("auditor", make_auditor(reviewer or configured_auditor(settings)))
    graph.add_node(
        "supervisor_final",
        make_supervisor_final(
            chosen, compliance_reviewer if compliance_reviewer is not None else _reviewer(settings)
        ),
    )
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
    settings: Settings | None = None,
    grounding: Any = None,
    reviewer: Any = None,
    compliance_reviewer: Any = None,
    verification: Any = None,
) -> SafetyDataSheet:
    """Run one mixture through the graph and return the finished document."""
    compiled = build_graph(
        substance_provider=substance_provider,
        agents=agents,
        verifier=verifier,
        snapshot_path=snapshot_path,
        settings=settings,
        grounding=grounding,
        reviewer=reviewer,
        compliance_reviewer=compliance_reviewer,
        verification=verification,
    )
    return _finished(compiled.invoke(SDSState(input=mixture_input)))


def final_state(
    mixture_input: MixtureInput,
    *,
    substance_provider: SubstanceProvider | None = None,
    agents: Sequence[SectionAgent] | None = None,
    verifier: Verifier | None = None,
    snapshot_path: Path | str = SNAPSHOT_PATH,
    settings: Settings | None = None,
    grounding: Any = None,
    reviewer: Any = None,
    compliance_reviewer: Any = None,
    verification: Any = None,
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
        settings=settings,
        grounding=grounding,
        reviewer=reviewer,
        compliance_reviewer=compliance_reviewer,
        verification=verification,
    )
    return SDSState.model_validate(compiled.invoke(SDSState(input=mixture_input)))


@dataclass
class RunCapture:
    """Where a streamed run leaves its finished state.

    A progress stream is not the whole of what a run produced: the API streams events to a
    browser and then has to render the document, the L5 report and the manifest from the same
    run rather than doing it again. The events are the stream's contract and stay as they are;
    a caller that needs more passes one of these and reads ``state`` when the stream ends.
    """

    state: SDSState | None = None


async def stream_sds(
    mixture_input: MixtureInput,
    *,
    substance_provider: SubstanceProvider | None = None,
    agents: Sequence[SectionAgent] | None = None,
    verifier: Verifier | None = None,
    snapshot_path: Path | str = SNAPSHOT_PATH,
    settings: Settings | None = None,
    grounding: Any = None,
    reviewer: Any = None,
    compliance_reviewer: Any = None,
    verification: Any = None,
    capture: RunCapture | None = None,
) -> AsyncIterator[StreamEvent]:
    """Run one mixture, yielding progress events as they happen.

    Three LangGraph streams are merged: the custom one the nodes write to, which is where
    ``node_started``, ``retry`` and ``validation_failed`` come from; the update stream, which
    says what each node wrote and so yields ``node_finished`` and ``section_ready``; and the
    values stream, whose last payload is the finished state. ``run_finished`` is built from
    that state, and ``capture`` is how a caller gets the rest of it.
    """
    compiled = build_graph(
        substance_provider=substance_provider,
        agents=agents,
        verifier=verifier,
        snapshot_path=snapshot_path,
        settings=settings,
        grounding=grounding,
        reviewer=reviewer,
        compliance_reviewer=compliance_reviewer,
        verification=verification,
    )
    yield StreamEvent(
        type="run_started",
        message=f"classifying a mixture of {len(mixture_input.components)} component(s)",
        data={"components": [c.iupac_name for c in mixture_input.components]},
    )

    final: dict[str, Any] | None = None
    try:
        async for mode, payload in compiled.astream(
            SDSState(input=mixture_input), stream_mode=["custom", "updates", "values"]
        ):
            if mode == "custom":
                yield StreamEvent.model_validate(payload)
                continue
            if mode == "values":
                final = payload if isinstance(payload, dict) else None
                continue
            for node, update in (payload or {}).items():
                for event in _update_events(node, update):
                    yield event
    except Exception as error:  # noqa: BLE001 - reported as an event, then re-raised
        yield StreamEvent(
            type="error",
            message=f"{type(error).__name__}: {error}",
            data={"error_type": type(error).__name__},
        )
        raise

    state = SDSState.model_validate(final) if final is not None else None
    if capture is not None:
        capture.state = state
    yield StreamEvent(type="run_finished", message="run finished", data=finish_data(state))


def finish_data(state: SDSState | None, *, reason: str = "") -> dict[str, Any]:
    """What ``run_finished`` carries.

    Everything a consumer needs to decide what to show without fetching the document: the
    deterministic verdict, the L5 status a reviewer acts on, and the three ways a component
    can have counted for nothing. ``passed`` and ``status`` are not the same claim — a sheet
    can meet every deterministic check and still need a human, because a section ran out of
    retries or the auditor raised something blocking — so both are reported.

    **No state means ``failed``, and never ``unknown``.** It used to mean ``unknown``, and a
    UI repeating the word put "Run finished — unknown" on the screen beside rows still
    showing "running", which is the one thing a progress display must not do: there are two
    outcomes a reader can act on and "unknown" is neither. A run that reached this function
    with nothing to report did not finish, and ``reason`` says what is known about why —
    short, and holding no provider text.
    """
    sheet = state.sds if state is not None else None
    report = state.final_compliance if state is not None else None
    return {
        "passed": bool(sheet and sheet.compliance.passed),
        "status": report.status if report is not None else "failed",
        "reason": reason,
        "sections": len(sheet.section_status) if sheet else 0,
        "unidentified_components": list(report.unidentified_components) if report else [],
        "components_without_concentration": (
            list(report.components_without_concentration) if report else []
        ),
        "components_without_hazard_data": (
            list(report.components_without_hazard_data) if report else []
        ),
    }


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
