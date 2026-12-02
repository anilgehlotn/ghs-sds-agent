"""The prose agents: grounding, citation checks, retries, and what they must never write.

Every test runs with a fake chat model or no model at all. Nothing here needs a key, an index
or a network.
"""

from pathlib import Path

import pytest
import yaml

from sds_agent.agents.grounding import Grounding, GroundingChunk
from sds_agent.agents.outputs import (
    EmergencyResponseOutput,
    HandlingExposureOutput,
    ProseField,
    ToxEcoRegOutput,
)
from sds_agent.agents.sections import (
    NO_EXPOSURE_LIMIT_SOURCE,
    PROMPT_VERSION,
    SECTION_9_PROPERTIES,
    TRANSPORT_OUT_OF_SCOPE,
    EmergencyResponseAgent,
    HandlingExposureAgent,
    ToxEcoRegAgent,
    acute_toxicity_estimates,
    prompt_files,
    regulatory_basis,
)
from sds_agent.agents.statements import statement_citation
from sds_agent.agents.validation import NO_DATA_REASON
from sds_agent.config import Settings
from sds_agent.graph import final_state, run_sds
from sds_agent.graph.nodes import snapshot_provider
from sds_agent.llm.client import LLMClient
from sds_agent.llm.fake import FakeChatModel
from sds_agent.models import (
    CitedText,
    Component,
    MixtureInput,
    NotDetermined,
    SafetyDataSheet,
)

MIXTURE_DIR = Path("eval/mixtures")
PROSE_SECTIONS = (4, 5, 6, 7, 10, 11, 12, 13)
"""The sections whose fields are prose. 8, 9, 14, 15 and 16 are deterministic."""


def mixture_files() -> list[Path]:
    """Every evaluation mixture."""
    return sorted(MIXTURE_DIR.glob("*.yaml"))


def load_mixture(path: Path) -> MixtureInput:
    """One evaluation mixture as graph input."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return MixtureInput(components=[Component(**c) for c in payload["components"]])


@pytest.fixture
def mixture() -> MixtureInput:
    """A mixture that classifies to several hazards, so the label is non-empty."""
    return load_mixture(MIXTURE_DIR / "m3_hydrochloric_acid_10.yaml")


class FakeState:
    """The parts of the graph state an agent reads."""

    def __init__(self, mixture: MixtureInput) -> None:
        from sds_agent.rule_engine import build_mixture_classification, classify_hazards

        self.input = mixture
        self.substances = snapshot_provider()(mixture)
        classification, notes = build_mixture_classification(
            classify_hazards(mixture.components, self.substances)
        )
        self.classification = classification
        self.label_notes = notes


def fake_client(tmp_path: Path, *answers: object) -> tuple[LLMClient, FakeChatModel]:
    """A client wired to a fake chat model, in live mode so nothing is cached between tests."""
    chat = FakeChatModel(answers=list(answers))
    settings = Settings(LLM_PROVIDER="fake", LLM_MODEL="fake-model-1", LLM_MODE="live")
    return LLMClient(settings=settings, cache_dir=tmp_path / "cache", chat_model=chat), chat


def chunk(
    chunk_id: str = "3.2.3.3", citation: str = "UN GHS Rev.11 §3.2.3.3, p. 135"
) -> GroundingChunk:
    """One citable passage."""
    return GroundingChunk(
        chunk_id=chunk_id,
        citation=citation,
        section_id=chunk_id,
        title="Classification of mixtures",
        text="Where the mixture has not been tested, the additivity approach applies.",
    )


def prose(text: str, *citations: str) -> ProseField:
    """One prose field."""
    return ProseField(text=text, citation_ids=list(citations))


def emergency_output(text: str, *citations: str) -> EmergencyResponseOutput:
    """An output whose every field carries the same text, for focused assertions."""
    field = prose(text, *citations)
    return EmergencyResponseOutput(
        **{name: field.model_copy() for name in EmergencyResponseOutput.model_fields}
    )


def handling_output(text: str, *citations: str) -> HandlingExposureOutput:
    """The same, for Sections 7 to 10."""
    field = prose(text, *citations)
    return HandlingExposureOutput(
        **{name: field.model_copy() for name in HandlingExposureOutput.model_fields}
    )


# ------------------------------------------------------------------------------------------
# A model writing valid prose
# ------------------------------------------------------------------------------------------


def test_valid_structured_output_populates_the_sections(tmp_path, mixture) -> None:
    """The happy path: cited prose reaches the section, marked as the model's words."""
    passage = chunk()
    client, chat = fake_client(
        tmp_path, emergency_output("Move the person to fresh air.", passage.chunk_id)
    )
    agent = EmergencyResponseAgent(client=client, grounding=_grounding([passage]))

    sections = agent.run(FakeState(mixture))

    assert chat.call_count == 1
    first_aid = sections[4]
    assert isinstance(first_aid.inhalation, CitedText)
    assert first_aid.inhalation.text == "Move the person to fresh air."
    assert first_aid.inhalation.citations == [passage.citation]
    assert first_aid.inhalation.source_type == "llm"
    assert agent.last_issues == []


def test_a_precautionary_code_is_an_acceptable_citation(tmp_path, mixture) -> None:
    """Annex 3 statements cite themselves, so a P-code on the label is allowed."""
    state = FakeState(mixture)
    code = state.classification.label.precautionary_statements[0].code
    client, _ = fake_client(tmp_path, emergency_output("Wash with water.", code))
    agent = EmergencyResponseAgent(client=client, grounding=_grounding([]))

    sections = agent.run(state)
    assert sections[4].inhalation.citations == [statement_citation(code)]
    assert agent.last_issues == []


def test_the_prompt_carries_the_rules_the_context_and_the_passages(tmp_path, mixture) -> None:
    """What the model is told is what the tests can hold it to."""
    passage = chunk()
    client, chat = fake_client(tmp_path, emergency_output("Text.", passage.chunk_id))
    EmergencyResponseAgent(client=client, grounding=_grounding([passage])).run(FakeState(mixture))

    prompt = chat.last_prompt
    assert "Never invent a number" in prompt
    assert "CLASSIFICATION (fixed by the rule engine" in prompt
    assert "H315" in prompt, "the classification should be in the briefing"
    assert passage.chunk_id in prompt
    assert passage.citation in prompt
    assert "hydrogen chloride" in prompt
    assert "CAS 7647-01-0" in prompt


# ------------------------------------------------------------------------------------------
# Citation and H-code checks
# ------------------------------------------------------------------------------------------


def test_an_invalid_citation_raises_an_l3_issue(tmp_path, mixture) -> None:
    """A citation not in the context is dropped and reported, never published."""
    client, _ = fake_client(
        tmp_path, emergency_output("Rinse the eye.", "UN GHS Rev.11 §9.9.9, p. 1")
    )
    agent = EmergencyResponseAgent(client=client, grounding=_grounding([chunk()]))

    sections = agent.run(FakeState(mixture))

    l3 = [issue for issue in agent.last_issues if issue.layer == "L3"]
    assert l3, "an unverifiable citation must be reported"
    assert l3[0].rule_id == "L3.citation.not_in_context"
    assert l3[0].section == 4
    assert isinstance(sections[4].inhalation, NotDetermined), "the claim must not be published"


def test_an_unknown_h_code_in_the_text_raises_an_l1_issue(tmp_path, mixture) -> None:
    """The model may describe a hazard; it may not classify one."""
    passage = chunk()
    client, _ = fake_client(
        tmp_path,
        emergency_output("This mixture is H350, a carcinogen.", passage.chunk_id),
    )
    agent = EmergencyResponseAgent(client=client, grounding=_grounding([passage]))
    agent.run(FakeState(mixture))

    l1 = [issue for issue in agent.last_issues if issue.layer == "L1"]
    assert l1, "an H-code the rule engine did not assign must be reported"
    assert l1[0].rule_id == "L1.hazard.h_code_not_classified"
    assert "H350" in l1[0].message


def test_a_classified_h_code_in_the_text_is_fine(tmp_path, mixture) -> None:
    """Describing a hazard the engine did assign is allowed."""
    state = FakeState(mixture)
    assigned = state.classification.hazards[0].h_code
    passage = chunk()
    client, _ = fake_client(
        tmp_path, emergency_output(f"Causes the effects of {assigned}.", passage.chunk_id)
    )
    agent = EmergencyResponseAgent(client=client, grounding=_grounding([passage]))
    agent.run(state)
    assert [issue for issue in agent.last_issues if issue.layer == "L1"] == []


def test_an_uncited_claim_is_not_published(tmp_path, mixture) -> None:
    """Prose with nothing behind it becomes a stated absence and is reported."""
    client, _ = fake_client(tmp_path, emergency_output("Use plenty of water."))
    agent = EmergencyResponseAgent(client=client, grounding=_grounding([chunk()]))

    sections = agent.run(FakeState(mixture))
    assert isinstance(sections[4].inhalation, NotDetermined)
    assert any(issue.rule_id == "L3.citation.claim_not_cited" for issue in agent.last_issues)


def test_no_data_available_needs_no_citation(tmp_path, mixture) -> None:
    """An admission of absence is not a claim, so it is recorded without complaint."""
    client, _ = fake_client(tmp_path, emergency_output("No data available."))
    agent = EmergencyResponseAgent(client=client, grounding=_grounding([chunk()]))

    sections = agent.run(FakeState(mixture))
    assert isinstance(sections[4].inhalation, NotDetermined)
    assert sections[4].inhalation.reason == NO_DATA_REASON
    assert agent.last_issues == []


# ------------------------------------------------------------------------------------------
# The retry, driven through the real graph
# ------------------------------------------------------------------------------------------


def test_a_bad_citation_is_retried_with_the_feedback_and_fixed(tmp_path, mixture) -> None:
    """The graph sends the agent back, the prompt quotes the issue, the second answer holds."""
    passage = chunk()
    client, chat = fake_client(
        tmp_path,
        emergency_output("Rinse the eye.", "UN GHS Rev.11 §9.9.9, p. 1"),
        emergency_output("Rinse the eye.", passage.chunk_id),
    )
    grounding = _grounding([passage])
    agents = _agents(client=client, grounding=grounding)
    state = final_state(mixture, agents=agents)

    assert chat.call_count == 2, "the first answer should have been rejected"
    assert "FIX THESE ISSUES" in chat.prompt_at(1)
    assert "L3.citation.not_in_context" in chat.prompt_at(1)
    assert state.retry_counts["emergency_response"] == 1

    assert state.compliance is not None
    assert state.compliance.passed is True
    assert state.section_status[4] == "ok"
    assert state.sds is not None
    assert state.sds.section_4.inhalation.citations == [passage.citation]


def test_a_persistently_bad_citation_ends_as_needs_review(tmp_path, mixture) -> None:
    """Two retries, then the section is flagged rather than quietly published."""
    client, chat = fake_client(tmp_path, emergency_output("Rinse.", "UN GHS Rev.11 §9.9.9, p. 1"))
    state = final_state(mixture, agents=_agents(client=client, grounding=_grounding([chunk()])))

    assert chat.call_count == 3, "one attempt plus two retries"
    assert state.section_status[4] == "needs_review"
    assert state.compliance is not None
    assert state.compliance.passed is False


# ------------------------------------------------------------------------------------------
# What the LLM is never allowed to produce
# ------------------------------------------------------------------------------------------


def test_exposure_limits_are_never_taken_from_the_model(tmp_path, mixture) -> None:
    """Section 8's limits are a stated absence even when the model returns some."""
    client, _ = fake_client(tmp_path, handling_output("TWA 5 ppm.", "3.2.3.3"))
    agent = HandlingExposureAgent(client=client, grounding=_grounding([chunk()]))

    sections = agent.run(FakeState(mixture))
    limits = sections[8].control_parameters
    assert isinstance(limits, NotDetermined)
    assert limits.reason == NO_EXPOSURE_LIMIT_SOURCE


def test_section_9_properties_are_never_taken_from_the_model(tmp_path, mixture) -> None:
    """Every property is a stated absence, one per property Annex 4 asks for."""
    client, _ = fake_client(tmp_path, handling_output("pH is 1.0.", "3.2.3.3"))
    agent = HandlingExposureAgent(client=client, grounding=_grounding([chunk()]))

    properties = agent.run(FakeState(mixture))[9].properties
    assert [p.name for p in properties] == list(SECTION_9_PROPERTIES)
    assert all(p.value is None and p.text is None for p in properties)
    assert all(p.not_determined_reason for p in properties)


def test_the_output_schemas_have_no_field_for_forbidden_data() -> None:
    """The schema is the first guarantee: there is nowhere to put a limit or a CAS number."""
    forbidden = ("control_parameters", "properties", "cas", "un_number", "packing_group")
    for schema in (EmergencyResponseOutput, HandlingExposureOutput, ToxEcoRegOutput):
        for name in forbidden:
            assert name not in schema.model_fields
    assert "acute_toxicity_estimates" not in ToxEcoRegOutput.model_fields


def test_section_14_is_out_of_scope_whatever_the_model_says(tmp_path, mixture) -> None:
    """Transport is a scope boundary, so the model is not consulted about it."""
    client, _ = fake_client(tmp_path, _tox_output("UN1789, packing group II.", "3.2.3.3"))
    agent = ToxEcoRegAgent(client=client, grounding=_grounding([chunk()]))

    transport = agent.run(FakeState(mixture))[14]
    for value in transport.model_dump().values():
        assert value["reason"] == TRANSPORT_OUT_OF_SCOPE


def test_acute_toxicity_estimates_come_from_the_rule_engine(mixture) -> None:
    """Section 11's numbers are the engine's derivations, quoted, not the model's."""
    state = FakeState(mixture)
    estimates = acute_toxicity_estimates(state.classification)
    assert isinstance(estimates, list)
    for line in estimates:
        assert "acute_toxicity" in line
        assert any(
            line.startswith(hazard.derivation.computation)
            for hazard in state.classification.hazards
        )


def test_section_15_states_the_classification_basis(mixture) -> None:
    """Regulatory information is what the system actually used, not a model's recollection."""
    state = FakeState(mixture)
    regulations = regulatory_basis(state.classification)
    joined = " ".join(entry.text for entry in regulations)
    assert state.classification.rule_pack in joined
    assert "Annex VI" in joined
    assert "ATP 23" in joined
    assert any("No national or regional regulatory inventory" in e.text for e in regulations)
    assert all(entry.source_type != "llm" for entry in regulations)


def _tox_output(text: str, *citations: str) -> ToxEcoRegOutput:
    """A Sections 11 to 13 output with the same text in every prose field."""
    field = prose(text, *citations)
    return ToxEcoRegOutput(
        toxicological_summaries=[field.model_copy()],
        **{
            name: field.model_copy()
            for name in ToxEcoRegOutput.model_fields
            if name != "toxicological_summaries"
        },
    )


# ------------------------------------------------------------------------------------------
# Template mode: no key, no network, no model
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", mixture_files(), ids=lambda p: p.stem)
def test_template_mode_runs_every_mixture(path: Path) -> None:
    """The whole system works with no credentials at all."""
    sheet = run_sds(load_mixture(path))
    assert isinstance(sheet, SafetyDataSheet)
    assert SafetyDataSheet.model_validate(sheet.model_dump()) == sheet
    assert sheet.compliance.passed is True
    assert set(sheet.manifest.models.values()) == {"template"}


@pytest.mark.parametrize("path", mixture_files(), ids=lambda p: p.stem)
def test_template_mode_writes_no_stubs(path: Path) -> None:
    """No prose field says an agent is unimplemented; absences give a real reason."""
    sheet = run_sds(load_mixture(path))
    for number in PROSE_SECTIONS:
        for name, value in sheet.section(number).model_dump().items():
            for reason in _reasons(value):
                assert "stub" not in reason.casefold(), f"section {number}.{name}"


@pytest.mark.parametrize("path", mixture_files(), ids=lambda p: p.stem)
def test_every_published_claim_is_cited(path: Path) -> None:
    """Prose exists only where something stands behind it."""
    sheet = run_sds(load_mixture(path))
    for number in PROSE_SECTIONS:
        for name, value in sheet.section(number).model_dump().items():
            for entry in _cited_texts(value):
                assert entry["citations"], f"section {number}.{name} has prose with no citation"


def test_template_prose_is_the_agreed_wording(mixture) -> None:
    """First aid is the precautionary statements themselves, cited to Annex 3."""
    sheet = run_sds(mixture)
    eye = sheet.section_4.eye_contact
    assert isinstance(eye, CitedText)
    assert "Rinse cautiously with water" in eye.text
    assert all(citation.startswith("UN GHS Rev.11 Annex 3, P") for citation in eye.citations)
    assert eye.source_type == "rule_engine", "no model wrote this"


def test_template_mode_needs_no_index(mixture) -> None:
    """Grounding is optional: the index is built locally and may simply not be there."""
    agent = EmergencyResponseAgent(client=None, grounding=Grounding(retriever=None))
    sections = agent.run(FakeState(mixture))
    assert isinstance(sections[4].eye_contact, CitedText)
    assert agent.last_issues == []


# ------------------------------------------------------------------------------------------
# Prompts
# ------------------------------------------------------------------------------------------


def test_every_agent_has_a_versioned_prompt() -> None:
    """A prompt is part of the system's behaviour, so it is versioned and recorded."""
    files = prompt_files()
    assert set(files) == {
        "system",
        "emergency_response",
        "handling_exposure",
        "tox_eco_reg",
        "auditor",
    }
    assert set(files.values()) == {PROMPT_VERSION}


def _grounding(chunks: list[GroundingChunk]) -> Grounding:
    """Grounding that offers exactly these passages and retrieves nothing."""

    class Fixed(Grounding):
        """Returns a fixed passage list."""

        def for_sections(self, classification: object, sections: tuple[int, ...]) -> list:
            """The configured passages, whatever was asked for."""
            return list(chunks)

    return Fixed(retriever=None)


def _agents(client: LLMClient, grounding: Grounding) -> list:
    """The four agents with one shared client and grounding."""
    from sds_agent.agents.base import IdentificationHazardsAgent

    return [
        IdentificationHazardsAgent(),
        EmergencyResponseAgent(client=client, grounding=grounding),
        HandlingExposureAgent(client=None, grounding=grounding),
        ToxEcoRegAgent(client=None, grounding=grounding),
    ]


def _reasons(value: object) -> list[str]:
    """Every ``NotDetermined`` reason inside one serialised field."""
    if isinstance(value, dict):
        if "reason" in value:
            return [str(value["reason"])]
        if "not_determined_reason" in value and value["not_determined_reason"]:
            return [str(value["not_determined_reason"])]
        return []
    if isinstance(value, list):
        return [reason for item in value for reason in _reasons(item)]
    return []


def _cited_texts(value: object) -> list[dict]:
    """Every serialised ``CitedText`` inside one field."""
    if isinstance(value, dict):
        return [value] if "citations" in value else []
    if isinstance(value, list):
        return [entry for item in value for entry in _cited_texts(item)]
    return []


# ------------------------------------------------------------------------------------------
# Grounding wired into L3 (#45)
# ------------------------------------------------------------------------------------------


def test_a_provision_the_book_does_not_have_is_an_l3_error(tmp_path, mixture) -> None:
    """With an index in the run, L3 resolves provision citations instead of giving up on them.

    The agent's own check passes here — the passage was in its context, so it was allowed to
    cite it — and the document check is the one that catches it: the citation names §9.9.9,
    and the book has no such section. Before #45 no retriever reached the verifier, so this
    came back as a single warning that citations could not be checked.
    """
    from tests.unit.graph.test_graph import _fixture_grounding

    passage = chunk(chunk_id="made-up", citation="UN GHS Rev.11 §9.9.9, p. 1")
    client, _ = fake_client(
        tmp_path, *[emergency_output("Rinse the skin with water.", passage.chunk_id)] * 3
    )

    state = final_state(
        mixture,
        agents=_agents(client=client, grounding=_grounding([passage])),
        grounding=_fixture_grounding(),
    )

    unknown = [issue for issue in state.issues if issue.rule_id == "L3.citation.unknown_section"]
    assert unknown, [issue.rule_id for issue in state.issues]
    assert "9.9.9" in unknown[0].message
    assert not [issue for issue in state.issues if issue.rule_id == "L3.index.unavailable"], (
        "the index was available, so nothing should say it was not"
    )
    assert state.section_status[4] == "needs_review"


def test_without_an_index_an_unverifiable_provision_is_a_warning(tmp_path, mixture) -> None:
    """CI has no index, and the same document must not be failed for an unchecked citation."""
    passage = chunk(chunk_id="made-up", citation="UN GHS Rev.11 §9.9.9, p. 1")
    client, _ = fake_client(
        tmp_path, emergency_output("Rinse the skin with water.", passage.chunk_id)
    )

    state = final_state(mixture, agents=_agents(client=client, grounding=_grounding([passage])))

    unavailable = [issue for issue in state.issues if issue.rule_id == "L3.index.unavailable"]
    assert unavailable and unavailable[0].severity == "warning"
    assert state.section_status[4] == "ok"
