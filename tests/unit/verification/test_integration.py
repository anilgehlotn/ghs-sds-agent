"""The claim-support judge, retry routing through the graph, and all six mixtures end to end."""

from pathlib import Path

import pytest
import yaml

from sds_agent.config import Settings
from sds_agent.graph import final_state
from sds_agent.llm.client import LLMClient
from sds_agent.llm.fake import FakeChatModel
from sds_agent.models import Component, MixtureInput
from sds_agent.verification import (
    ClaimJudge,
    SupportVerdict,
    VerificationSettings,
    errors,
    summarise,
    verify_sds,
    warnings,
)
from tests.unit.verification.conftest import Case, mixture_files

# ==========================================================================================
# The optional claim-support judge
# ==========================================================================================


def judge(tmp_path, *verdicts: object, pages: dict[str, str] | None = None) -> ClaimJudge:
    """A judge wired to a fake model and a stand-in retriever."""
    chat = FakeChatModel(answers=list(verdicts))
    client = LLMClient(
        settings=Settings(LLM_PROVIDER="fake", LLM_MODEL="fake-model-1", LLM_MODE="live"),
        cache_dir=tmp_path / "cache",
        chat_model=chat,
    )
    return ClaimJudge(client=client, retriever=_StubRetriever(pages or {"3.2.3.3": "135"}))


def test_the_judge_is_off_by_default(irritant: Case) -> None:
    """It costs money and can be wrong, so nothing runs it unasked."""
    assert VerificationSettings().claim_support is False
    found = verify_sds(irritant.sds, irritant.classification, irritant.mixture)
    assert not [one for one in found if one.rule_id.startswith("L3.claim")]


def test_a_supported_claim_passes(tmp_path, irritant: Case) -> None:
    """The judge agrees, so nothing is reported."""
    sds = irritant.with_text(
        4, "inhalation", "Additivity applies to this mixture.", "UN GHS Rev.11 §3.2.3.3, p. 135"
    )
    found = judge(tmp_path, SupportVerdict(supported=True)).check(sds)
    assert found == []


def test_an_unsupported_claim_is_reported(tmp_path, irritant: Case) -> None:
    """The judge disagrees, so a reviewer is told which claim and which citation."""
    sds = irritant.with_text(
        4,
        "inhalation",
        "Administer two litres of milk.",
        "UN GHS Rev.11 §3.2.3.3, p. 135",
    )
    found = judge(
        tmp_path,
        SupportVerdict(supported=False, reason="The passage is about classification."),
    ).check(sds)

    assert len(found) == 1
    assert found[0].rule_id == "L3.claim.unsupported_by_citation"
    assert found[0].layer == "L3"
    assert found[0].section == 4
    assert "The passage is about classification." in found[0].message
    assert "Administer two litres of milk." in found[0].message


def test_an_unsupported_claim_is_only_a_warning(tmp_path, irritant: Case) -> None:
    """The judge is an LLM too; a disagreement it cannot settle must not force a retry."""
    sds = irritant.with_text(4, "inhalation", "Something odd.", "UN GHS Rev.11 §3.2.3.3, p. 135")
    found = judge(tmp_path, SupportVerdict(supported=False, reason="No.")).check(sds)
    assert found[0].severity == "warning"
    assert errors(found) == []


def test_the_judge_ignores_template_prose(tmp_path, irritant: Case) -> None:
    """Template text is the statement verbatim, so there is no gap to judge."""
    chat = FakeChatModel(answers=[SupportVerdict(supported=False, reason="should not run")])
    client = LLMClient(
        settings=Settings(LLM_PROVIDER="fake", LLM_MODEL="fake-model-1", LLM_MODE="live"),
        cache_dir=tmp_path / "cache",
        chat_model=chat,
    )
    found = ClaimJudge(client=client, retriever=_StubRetriever({})).check(irritant.sds)
    assert found == []
    assert chat.call_count == 0, "no model should be consulted for deterministic prose"


def test_the_judge_skips_a_citation_it_cannot_fetch(tmp_path, irritant: Case) -> None:
    """An Annex 3 statement is its own text, and a provision needs the index."""
    sds = irritant.with_text(
        4, "inhalation", "Move to fresh air.", "UN GHS Rev.11 Annex 3, P304+P340"
    )
    chat = FakeChatModel(answers=[SupportVerdict(supported=False)])
    client = LLMClient(
        settings=Settings(LLM_PROVIDER="fake", LLM_MODEL="fake-model-1", LLM_MODE="live"),
        cache_dir=tmp_path / "cache",
        chat_model=chat,
    )
    assert ClaimJudge(client=client, retriever=_StubRetriever({})).check(sds) == []
    assert chat.call_count == 0


def test_the_judge_runs_through_verify_sds_when_enabled(tmp_path, irritant: Case) -> None:
    """Wired through the settings, so a caller turns it on in one place."""
    sds = irritant.with_text(4, "inhalation", "A claim.", "UN GHS Rev.11 §3.2.3.3, p. 135")
    settings = VerificationSettings(
        retriever=_StubRetriever({"3.2.3.3": "135"}),
        claim_support=True,
        claim_judge=judge(tmp_path, SupportVerdict(supported=False, reason="Unrelated.")),
    )
    found = verify_sds(sds, irritant.classification, irritant.mixture, settings=settings)
    assert "L3.claim.unsupported_by_citation" in {one.rule_id for one in found}


def test_the_judge_prompt_asks_only_about_support(tmp_path, irritant: Case) -> None:
    """A judge asked to review style would report style."""
    sds = irritant.with_text(4, "inhalation", "A claim.", "UN GHS Rev.11 §3.2.3.3, p. 135")
    chat = FakeChatModel(answers=[SupportVerdict(supported=True)])
    client = LLMClient(
        settings=Settings(LLM_PROVIDER="fake", LLM_MODEL="fake-model-1", LLM_MODE="live"),
        cache_dir=tmp_path / "cache",
        chat_model=chat,
    )
    ClaimJudge(client=client, retriever=_StubRetriever({"3.2.3.3": "135"})).check(sds)

    prompt = chat.last_prompt
    assert "whether the passage supports the sentence" in prompt
    assert "Do not judge whether the sentence is good advice" in prompt
    assert "A claim." in prompt


class _StubRetriever:
    """Answers the section lookups with a fixed passage per section id."""

    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages

    def get_sections(self, section_id: str, annex: int | None = None) -> list[object]:
        """Every stand-in chunk for the section; one here, since each has one page."""
        pages = self.pages.get(section_id)
        if pages is None:
            return []

        class _Chunk:
            """Only what the checks read."""

        chunk = _Chunk()
        chunk.pages = pages  # type: ignore[attr-defined]
        chunk.text = f"The text of {section_id}."  # type: ignore[attr-defined]
        return [chunk]

    def get_section(self, section_id: str, annex: int | None = None) -> object | None:
        """The first chunk of the section."""
        found = self.get_sections(section_id, annex=annex)
        return found[0] if found else None


# ==========================================================================================
# Routing through the graph
# ==========================================================================================


def test_an_l2_error_on_section_8_retries_only_the_handling_agent(
    corrosive_aquatic: Case,
) -> None:
    """A blanked Section 8 field is the handling agent's to fix, and nobody else runs again."""
    from sds_agent.agents.base import default_agents
    from sds_agent.verification import check_cross_section

    agents = [_Recording(agent) for agent in default_agents()]
    blank_skin = _BlankField(section=8, field="skin_protection")

    state = final_state(
        corrosive_aquatic.mixture,
        agents=[*agents[:3], agents[3]],
        verifier=lambda s: check_cross_section(
            _sheet_with(s, blank_skin), corrosive_aquatic.classification
        ),
    )

    assert state.retry_counts == {"handling_exposure": 2}, "two retries, then it gives up"
    by_name = {agent.name: agent for agent in agents}
    assert by_name["handling_exposure"].calls == 3
    assert by_name["emergency_response"].calls == 1
    assert by_name["tox_eco_reg"].calls == 1
    assert by_name["identification_hazards"].calls == 1
    assert state.section_status[8] == "needs_review"


def test_a_real_l2_failure_routes_and_reports(irritant: Case) -> None:
    """End to end: the issue reaches the owning agent and the section is flagged."""
    from sds_agent.verification import check_cross_section

    state = final_state(
        irritant.mixture,
        verifier=lambda s: check_cross_section(
            _sheet_with(s, _BlankField(4, "eye_contact")),
            _with_h_code(irritant.classification, "H318"),
        ),
    )
    assert state.retry_counts.get("emergency_response") == 2
    assert state.section_status[4] == "needs_review"
    assert state.compliance is not None
    assert state.compliance.passed is False
    assert "L2.eye_damage.first_aid_eye" in {issue.rule_id for issue in state.compliance.issues}


class _Recording:
    """Counts an agent's runs."""

    def __init__(self, inner: object) -> None:
        self.inner = inner
        self.name = inner.name  # type: ignore[attr-defined]
        self.owned_sections = inner.owned_sections  # type: ignore[attr-defined]
        self.calls = 0

    def run(self, state: object, feedback: object = None) -> dict:
        """Run the wrapped agent, counting the attempt."""
        self.calls += 1
        return self.inner.run(state, feedback)  # type: ignore[attr-defined]

    @property
    def last_issues(self) -> list:
        """The wrapped agent's own findings."""
        return getattr(self.inner, "last_issues", [])


class _BlankField:
    """Which field to blank in the draft a verifier sees."""

    def __init__(self, section: int, field: str) -> None:
        self.section = section
        self.field = field


def _sheet_with(state: object, blank: _BlankField) -> object:
    """The graph's draft sheet with one field blanked, to drive a deterministic failure."""
    from sds_agent.graph.nodes import draft_sheet
    from sds_agent.models import NotDetermined

    sheet = draft_sheet(state)  # type: ignore[arg-type]
    assert sheet is not None
    payload = sheet.model_dump()
    payload[f"section_{blank.section}"][blank.field] = NotDetermined(
        reason="blanked by a test"
    ).model_dump()
    return type(sheet).model_validate(payload)


def _with_h_code(classification: object, code: str) -> object:
    """The classification with one more hazard statement, to trigger a rule."""
    from sds_agent.models import Statement

    payload = classification.model_dump()  # type: ignore[attr-defined]
    payload["label"]["hazard_statements"].append(
        Statement(code=code, text="Causes serious eye damage").model_dump()
    )
    return type(classification).model_validate(payload)  # type: ignore[attr-defined]


# ==========================================================================================
# All six mixtures, end to end
# ==========================================================================================


def load(path: Path) -> MixtureInput:
    """One evaluation mixture."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return MixtureInput(components=[Component(**c) for c in payload["components"]])


@pytest.mark.parametrize("path", mixture_files(), ids=lambda p: p.stem)
def test_template_mode_has_no_blocking_issues(path: Path) -> None:
    """Every evaluation mixture verifies clean with no key and no network."""
    case = Case(path.stem)
    found = verify_sds(case.sds, case.classification, case.mixture)
    assert errors(found) == [], [one.rule_id for one in errors(found)]


@pytest.mark.parametrize("path", mixture_files(), ids=lambda p: p.stem)
def test_the_graph_passes_every_mixture(path: Path) -> None:
    """The same thing through the graph, with the auditor running too."""
    state = final_state(load(path))
    assert state.compliance is not None
    assert state.compliance.passed is True
    assert state.retry_counts == {}
    assert all(status == "ok" for status in state.section_status.values())


def test_the_summary_counts_by_layer_and_rule(corrosive_aquatic: Case) -> None:
    """What the integration report prints."""
    sds = corrosive_aquatic.blanked(12, "ecotoxicity")
    found = verify_sds(sds, corrosive_aquatic.classification, corrosive_aquatic.mixture)
    counts = summarise(found)
    assert counts["errors"] >= 1
    assert counts["by_layer"]["L2"] >= 1
    assert "L2.aquatic.ecotoxicity" in counts["by_rule"]
    assert counts["total"] == len(errors(found)) + len(warnings(found))
