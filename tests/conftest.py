"""Defaults every test runs under.

One thing is forced here: **no test uses the real Purple Book index.** A normal run now
grounds itself in the built index (#45), and the index is produced locally and git-ignored, so
a test that quietly picked it up would be testing something CI has never seen — passing here
and skipping, or failing, there. The default is replaced with grounding that has no retriever,
which is exactly the state CI runs in.

A test about grounding builds what it needs instead: a handful of fixture chunks, or a loader
that is monkeypatched to raise. The tests that genuinely want the real thing are marked
``requires_index`` and load it themselves, and they skip when it is absent.
"""

from collections.abc import Iterator
from typing import Any

import pytest

from sds_agent.agents import grounding as grounding_module

NO_GROUNDING_IN_TESTS = "the index is not used in tests"

PROVIDER_KEYS = ("GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
"""The keys a developer may have in ``.env`` and CI never has."""


@pytest.fixture(scope="session", autouse=True)
def template_mode_in_tests() -> Iterator[None]:
    """Pin the suite to template mode, whatever the environment configures.

    ``Settings`` reads ``.env``, so a developer with a provider key had every test that runs
    the graph without injecting agents calling a real model: minutes of wall clock, money, and
    assertions about prose that a model writes differently each time. Measured when a Gemini
    key first appeared here — 29 failures and 6 minutes 41, none of them about the code.

    The same argument as the grounding fixture above. CI has no key, so a test that picks one
    up is testing something CI has never seen. A test that wants a provider builds its own
    ``Settings(LLM_PROVIDER="fake", ...)`` and is unaffected by this.
    """
    patch = pytest.MonkeyPatch()
    patch.setenv("LLM_PROVIDER", "template")
    patch.setenv("LLM_MODEL", "")
    for key in PROVIDER_KEYS:
        patch.delenv(key, raising=False)
    yield
    patch.undo()


@pytest.fixture(scope="session", autouse=True)
def no_default_grounding() -> Iterator[None]:
    """Make ``default_grounding`` return nothing, wherever it is looked up.

    Session-scoped on purpose. A module-scoped fixture that runs a mixture through the graph
    is built before any function-scoped fixture gets a chance to patch anything, so a
    function-scoped version of this would let exactly those tests pick up the real index.
    """
    patch = pytest.MonkeyPatch()
    empty = grounding_module.Grounding(retriever=None, unavailable_reason=NO_GROUNDING_IN_TESTS)

    def no_index(*_: Any, **__: Any) -> grounding_module.Grounding:
        """What a machine with no index gets."""
        return empty

    patch.setattr(grounding_module, "default_grounding", no_index)
    patch.setattr("sds_agent.graph.builder.default_grounding", no_index)
    yield
    patch.undo()
