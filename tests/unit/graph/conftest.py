"""Fixtures for the graph tests. No network, no LLM, no live data service.

Substances come from the committed snapshot, which is what every other offline part of the
system reads, so the graph is exercised against the same data the evaluation will use.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

from sds_agent.agents.base import SectionAgent, default_agents
from sds_agent.graph.state import SDSState
from sds_agent.models import Component, MixtureInput, VerificationIssue

MIXTURE_DIR = Path("eval/mixtures")


def mixture_files() -> list[Path]:
    """Every evaluation mixture, in a stable order."""
    return sorted(MIXTURE_DIR.glob("*.yaml"))


def load_mixture(path: Path) -> MixtureInput:
    """One evaluation mixture as graph input."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return MixtureInput(components=[Component(**component) for component in payload["components"]])


@pytest.fixture
def mixture() -> MixtureInput:
    """A two-component mixture that classifies to something, so Section 2 is non-empty."""
    return load_mixture(MIXTURE_DIR / "m3_hydrochloric_acid_10.yaml")


class RecordingAgent:
    """Wraps an agent and counts how many times it ran, with the feedback it was given."""

    def __init__(self, inner: SectionAgent) -> None:
        self.inner = inner
        self.name = inner.name
        self.owned_sections = inner.owned_sections
        self.calls = 0
        self.feedback_seen: list[list[VerificationIssue] | None] = []

    def run(self, state: Any, feedback: list[VerificationIssue] | None = None) -> dict[int, object]:
        """Run the wrapped agent, recording the attempt."""
        self.calls += 1
        self.feedback_seen.append(feedback)
        return self.inner.run(state, feedback)


@pytest.fixture
def recording_agents() -> list[RecordingAgent]:
    """The four real agents, each wrapped so a test can count its runs."""
    return [RecordingAgent(agent) for agent in default_agents()]


def by_name(agents: list[RecordingAgent]) -> dict[str, RecordingAgent]:
    """The recording agents keyed by name."""
    return {agent.name: agent for agent in agents}


def failing_verifier(section: int, times: int) -> "tuple[Any, list[int]]":
    """A verifier that reports an error on one section for its first ``times`` calls.

    Returns the verifier and a list its call count can be read from, so a test can tell how
    often verification ran as well as how often an agent did.
    """
    calls: list[int] = []

    def verify(state: SDSState) -> list[VerificationIssue]:
        calls.append(1)
        if len(calls) > times:
            return []
        return [
            VerificationIssue(
                layer="L3",
                section=section,
                field="inhalation",
                rule_id="test.always_fails",
                message=f"injected failure for section {section}",
                severity="error",
            )
        ]

    return verify, calls
