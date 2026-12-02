"""The graph end to end: every mixture, the fan-out, the retry loop and the manifest."""

from pathlib import Path

import pytest

from sds_agent.agents.base import default_agents
from sds_agent.agents.sections import PROMPT_VERSION
from sds_agent.graph import MAX_RETRIES, NODE_ORDER, build_graph, final_state, run_sds
from sds_agent.graph.nodes import input_sha256
from sds_agent.models import (
    SECTION_MODELS,
    CitedText,
    MixtureInput,
    NotDetermined,
    SafetyDataSheet,
)
from sds_agent.rule_engine import build_mixture_classification, classify_hazards
from tests.unit.graph.conftest import (
    RecordingAgent,
    by_name,
    failing_verifier,
    load_mixture,
    mixture_files,
)

# ------------------------------------------------------------------------------------------
# End to end, over the real evaluation mixtures
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", mixture_files(), ids=lambda p: p.stem)
def test_every_mixture_produces_a_valid_sheet(path: Path) -> None:
    """Each evaluation mixture runs through the graph and yields a complete document."""
    sheet = run_sds(load_mixture(path))
    assert isinstance(sheet, SafetyDataSheet)
    # Re-validating is what proves it is well formed, not merely constructed.
    assert SafetyDataSheet.model_validate(sheet.model_dump()) == sheet
    assert sorted(sheet.section_status) == sorted(SECTION_MODELS)
    assert sheet.compliance.passed is True


@pytest.mark.parametrize("path", mixture_files(), ids=lambda p: p.stem)
def test_section_2_is_the_rule_engine_result(path: Path) -> None:
    """The classification in Section 2 is the engine's, unaltered.

    This is the invariant the whole design rests on: no agent may assign or change a hazard.
    """
    mixture = load_mixture(path)
    sheet = run_sds(mixture)

    expected, expected_notes = build_mixture_classification(
        classify_hazards(mixture.components, _snapshot_for(mixture))
    )
    assert sheet.section_2.classification == expected
    assert sheet.section_2.label_notes == expected_notes


@pytest.mark.parametrize("path", mixture_files(), ids=lambda p: p.stem)
def test_section_3_lists_every_component(path: Path) -> None:
    """Section 3 reports all components, in the order given, with their concentrations."""
    mixture = load_mixture(path)
    sheet = run_sds(mixture)
    assert [entry.iupac_name for entry in sheet.section_3.components] == [
        component.iupac_name for component in mixture.components
    ]
    assert [entry.concentration_pct for entry in sheet.section_3.components] == [
        component.concentration_pct for component in mixture.components
    ]


def _snapshot_for(mixture: MixtureInput) -> dict:
    """The substance records the graph would resolve for this mixture."""
    from sds_agent.graph.nodes import snapshot_provider

    return snapshot_provider()(mixture)


def test_prose_sections_are_written_not_stubbed(mixture: MixtureInput) -> None:
    """Template mode writes real cited advice, so Section 4 is prose rather than an absence."""
    sheet = run_sds(mixture)
    assert isinstance(sheet.section_4.inhalation, CitedText)
    assert sheet.section_4.inhalation.citations
    assert isinstance(sheet.section_13.disposal_methods, CitedText | NotDetermined)


def test_section_9_states_an_absence_per_property(mixture: MixtureInput) -> None:
    """Section 9 is undetermined property by property, not once for the section."""
    sheet = run_sds(mixture)
    assert len(sheet.section_9.properties) > 1
    assert all(
        prop.not_determined_reason is not None and prop.value is None
        for prop in sheet.section_9.properties
    )


def test_section_14_gives_the_real_reason(mixture: MixtureInput) -> None:
    """Transport is out of scope, and the section says so."""
    sheet = run_sds(mixture)
    reason = sheet.section_14.un_number.reason
    assert "transport classification" in reason
    assert "stub" not in reason


# ------------------------------------------------------------------------------------------
# Shape of the graph
# ------------------------------------------------------------------------------------------


def test_the_compiled_graph_has_exactly_the_declared_nodes() -> None:
    """``NODE_ORDER`` is the documented run order and must match what was built."""
    built = {
        name for name in build_graph().get_graph().nodes if name not in ("__start__", "__end__")
    }
    assert built == set(NODE_ORDER)


def test_the_three_followers_fan_out_from_identification() -> None:
    """All three run after Sections 1-3, in parallel rather than in sequence."""
    edges = {(edge.source, edge.target) for edge in build_graph().get_graph().edges}
    for follower in ("emergency_response", "handling_exposure", "tox_eco_reg"):
        assert ("identification_hazards", follower) in edges
        assert (follower, "verify") in edges
    # None of them waits on another, which is what makes the fan-out parallel.
    assert not any(
        (left, right) in edges
        for left in ("emergency_response", "handling_exposure", "tox_eco_reg")
        for right in ("emergency_response", "handling_exposure", "tox_eco_reg")
        if left != right
    )


def test_all_three_agents_run_after_identification(
    mixture: MixtureInput, recording_agents: list[RecordingAgent]
) -> None:
    """Every agent ran exactly once on a clean run, and all sections were written."""
    sheet = run_sds(mixture, agents=recording_agents)
    assert [agent.calls for agent in recording_agents] == [1, 1, 1, 1]
    assert sorted(sheet.section_status) == sorted(SECTION_MODELS)


def test_an_agent_may_not_write_a_section_it_does_not_own(mixture: MixtureInput) -> None:
    """The guard exists because a stray section would silently overwrite another agent's."""

    class Trespasser:
        """Writes Section 2, which belongs to the identification agent."""

        name = "emergency_response"
        owned_sections = (4, 5, 6)

        def run(self, state: object, feedback: object = None) -> dict[int, object]:
            """Return a section this agent has no business writing."""
            return {2: "not a section model"}

    agents = [agent for agent in default_agents() if agent.name != "emergency_response"] + [
        Trespasser()
    ]
    with pytest.raises(ValueError, match="wrote sections it does not own"):
        run_sds(mixture, agents=agents)


# ------------------------------------------------------------------------------------------
# The retry loop
# ------------------------------------------------------------------------------------------


def test_a_single_failure_retries_only_the_owning_agent(
    mixture: MixtureInput, recording_agents: list[RecordingAgent]
) -> None:
    """Section 4 fails once, so only its agent runs again and the document still passes."""
    verifier, verify_calls = failing_verifier(section=4, times=1)
    state = final_state(mixture, agents=recording_agents, verifier=verifier)
    agents = by_name(recording_agents)

    assert agents["emergency_response"].calls == 2
    assert state.retry_counts["emergency_response"] == 1
    assert agents["handling_exposure"].calls == 1
    assert agents["tox_eco_reg"].calls == 1
    assert agents["identification_hazards"].calls == 1
    assert len(verify_calls) == 2

    assert state.compliance is not None
    assert state.compliance.passed is True
    assert state.section_status[4] == "ok"


def test_the_retried_agent_is_given_the_issues_to_fix(
    mixture: MixtureInput, recording_agents: list[RecordingAgent]
) -> None:
    """A retry is targeted: the agent receives the issues, not a bare instruction to redo."""
    verifier, _ = failing_verifier(section=4, times=1)
    final_state(mixture, agents=recording_agents, verifier=verifier)
    emergency = by_name(recording_agents)["emergency_response"]

    assert emergency.feedback_seen[0] is None
    second = emergency.feedback_seen[1]
    assert second is not None
    assert [issue.rule_id for issue in second] == ["test.always_fails"]
    # The agents that were not at fault are never handed feedback.
    assert by_name(recording_agents)["tox_eco_reg"].feedback_seen == [None]


def test_a_persistent_failure_stops_after_two_retries(
    mixture: MixtureInput, recording_agents: list[RecordingAgent]
) -> None:
    """Three runs in total, then the section is flagged rather than retried forever."""
    verifier, verify_calls = failing_verifier(section=4, times=99)
    state = final_state(mixture, agents=recording_agents, verifier=verifier)
    agents = by_name(recording_agents)

    assert agents["emergency_response"].calls == 1 + MAX_RETRIES == 3
    assert state.retry_counts["emergency_response"] == MAX_RETRIES
    assert len(verify_calls) == 3
    assert agents["handling_exposure"].calls == 1

    assert state.section_status[4] == "needs_review"
    assert state.compliance is not None
    assert state.compliance.passed is False
    assert any(issue.rule_id == "test.always_fails" for issue in state.compliance.issues)


def test_only_the_failing_section_needs_review(
    mixture: MixtureInput, recording_agents: list[RecordingAgent]
) -> None:
    """Sections 5 and 6 share an agent with 4 but were not at fault, so they stay ok."""
    verifier, _ = failing_verifier(section=4, times=99)
    state = final_state(mixture, agents=recording_agents, verifier=verifier)
    assert state.section_status[4] == "needs_review"
    assert state.section_status[5] == "ok"
    assert state.section_status[6] == "ok"
    assert state.section_status[2] == "ok"


def test_a_persistent_failure_still_assembles_a_document(mixture: MixtureInput) -> None:
    """A run that cannot be fixed still produces a sheet, marked as needing review."""
    verifier, _ = failing_verifier(section=4, times=99)
    sheet = run_sds(mixture, verifier=verifier)
    assert isinstance(sheet, SafetyDataSheet)
    assert sheet.section_status[4] == "needs_review"
    assert sheet.compliance.passed is False


def test_max_retries_is_two() -> None:
    """The bound is a named constant, not scattered through the routing."""
    assert MAX_RETRIES == 2


# ------------------------------------------------------------------------------------------
# Input validation
# ------------------------------------------------------------------------------------------


def test_a_mixture_with_no_concentrations_fails_validation() -> None:
    """Nothing can be summed, so the run reports it and the document does not pass."""
    mixture = MixtureInput(components=[{"iupac_name": "ethanol"}])  # type: ignore[list-item]
    state = final_state(mixture)
    assert [issue.rule_id for issue in state.input_issues] == ["L0.input.no_concentrations"]
    assert state.compliance is not None
    assert state.compliance.passed is False
    assert state.sds is not None, "a failed validation still produces a document"


# ------------------------------------------------------------------------------------------
# The manifest
# ------------------------------------------------------------------------------------------


def test_the_same_input_gives_the_same_digest(mixture: MixtureInput) -> None:
    """The manifest pins the input, so two runs of one mixture agree."""
    first = run_sds(mixture)
    second = run_sds(mixture)
    assert first.manifest.input_sha256 == second.manifest.input_sha256
    assert len(first.manifest.input_sha256) == 64


def test_a_different_input_gives_a_different_digest(mixture: MixtureInput) -> None:
    """A digest that ignored the components would pin nothing."""
    other = load_mixture(mixture_files()[0])
    if other == mixture:
        other = load_mixture(mixture_files()[1])
    assert input_sha256(mixture) != input_sha256(other)


def test_the_manifest_records_the_run(mixture: MixtureInput) -> None:
    """Rule pack, snapshot and the model behind each agent are all recorded."""
    sheet = run_sds(mixture)
    manifest = sheet.manifest
    assert manifest.rule_pack == sheet.section_2.classification.rule_pack
    assert manifest.substance_snapshot_id.startswith("substances.json@")
    assert set(manifest.models) == {agent.name for agent in default_agents()}
    assert set(manifest.models.values()) == {"template"}, "template mode calls no model"
    assert manifest.prompt_versions["emergency_response"] == PROMPT_VERSION


def test_the_committed_diagram_matches_the_graph() -> None:
    """``docs/graph.mmd`` is drawn from the graph, so it must not drift from it.

    Redraw with ``python -c "from sds_agent.graph import draw_mermaid; draw_mermaid()"``.
    """
    diagram = Path("docs/graph.mmd")
    assert diagram.exists(), "docs/graph.mmd is missing; redraw it"
    assert diagram.read_text(encoding="utf-8") == build_graph().get_graph().draw_mermaid(), (
        "docs/graph.mmd is out of date; redraw it"
    )


# ------------------------------------------------------------------------------------------
# Grounding (#45)
# ------------------------------------------------------------------------------------------


def test_a_default_run_grounds_itself_in_the_index(
    monkeypatch: pytest.MonkeyPatch, mixture: MixtureInput
) -> None:
    """The bug #45 reported: the default was an empty ``Grounding``, so agents got nothing.

    The index itself is a fixture one. What is being tested is the wiring — that a caller who
    passes no grounding gets the built index rather than nothing at all — and the real index
    is git-ignored, so CI could never check that.
    """
    from sds_agent.graph.builder import configured_agents

    grounding = _fixture_grounding()
    monkeypatch.setattr("sds_agent.graph.builder.default_grounding", lambda: grounding)

    agents = configured_agents()
    prose_agents = [agent for agent in agents if hasattr(agent, "grounding")]

    assert len(prose_agents) == 3, "the three prose agents are the ones that cite passages"
    assert all(agent.grounding is grounding for agent in prose_agents)

    state = final_state(mixture)

    assert state.grounding == f"Purple Book index ({grounding.chunk_count} chunks)"
    assert state.sds is not None, "the run finished"

    offered = _passages_per_agent(mixture, grounding)
    assert set(offered) == {"emergency_response", "handling_exposure", "tox_eco_reg"}
    assert all(count > 0 for count in offered.values()), offered


def test_a_run_without_an_index_says_so_rather_than_nothing(mixture: MixtureInput) -> None:
    """A sheet written with no passages must not look like one written with them."""
    state = final_state(mixture)
    assert state.grounding.startswith("none, "), state.grounding
    assert state.sds is not None, "and the run still finishes"


def test_injected_agents_keep_their_own_grounding(mixture: MixtureInput) -> None:
    """A caller that brings agents brings their grounding, and the manifest reports that one."""
    from sds_agent.agents.base import IdentificationHazardsAgent
    from sds_agent.agents.sections import (
        EmergencyResponseAgent,
        HandlingExposureAgent,
        ToxEcoRegAgent,
    )

    grounding = _fixture_grounding()
    agents = [
        IdentificationHazardsAgent(),
        EmergencyResponseAgent(client=None, grounding=grounding),
        HandlingExposureAgent(client=None, grounding=grounding),
        ToxEcoRegAgent(client=None, grounding=grounding),
    ]

    state = final_state(mixture, agents=agents)

    assert state.grounding == f"Purple Book index ({grounding.chunk_count} chunks)"


def test_l3_checks_the_document_against_the_same_index_the_agents_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3 could parse a Purple Book citation but not check it; now it can.

    Before #45 the default verification carried no retriever, so a citation naming a provision
    that does not exist was reported once as a warning that the index was unavailable. The
    index the agents retrieve from is now the one L3 resolves citations against.
    """
    from sds_agent.graph.builder import _verification

    grounding = _fixture_grounding()
    settings = _verification(grounding)
    assert settings.retriever is grounding.retriever

    index = grounding.retriever.index
    assert index.by_section.get("A4.3.4") is not None
    assert index.by_section.get("9.9.9") is None, "nothing in the book is numbered 9.9.9"


def _fixture_grounding():
    """Grounding over a handful of chunks, with no embedding model and no vector store."""
    from sds_agent.agents.grounding import Grounding
    from tests.unit.agents.test_grounding import _FIXTURE_CHUNKS, _retriever

    return Grounding(retriever=_retriever(_FIXTURE_CHUNKS))


def _passages_per_agent(mixture: MixtureInput, grounding: object) -> dict[str, int]:
    """How many passages each prose agent is offered for this mixture.

    The count #45 is about. It was zero for every agent on every mixture, and nothing in the
    output said so.
    """
    from sds_agent.agents.sections import (
        EmergencyResponseAgent,
        HandlingExposureAgent,
        ToxEcoRegAgent,
    )

    classification = build_mixture_classification(
        classify_hazards(mixture.components, _snapshot(mixture))
    )[0]
    return {
        agent.name: len(
            grounding.for_sections(classification, agent.owned_sections)  # type: ignore[attr-defined]
        )
        for agent in (EmergencyResponseAgent, HandlingExposureAgent, ToxEcoRegAgent)
    }


def _snapshot(mixture: MixtureInput) -> dict:
    """The committed substance records for one mixture."""
    from sds_agent.graph.nodes import snapshot_provider

    return snapshot_provider()(mixture)
